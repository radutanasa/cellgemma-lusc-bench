"""Baseline B4: Rhaister Linear Two-Way ALS + Zero-Shot Diagonal Ridge (`Rhaister-O`).

Implements CellGemma Sec. M.3.2:
1. Two-way additive Alternating Least Squares (ALS) with L2 regularization:
       Y_{c, t} ≈ mu + u_t + v_c
   separating global mean `mu`, perturbation effect `u_t`, and cell-line effect `v_c`.
2. Zero-shot Diagonal Ridge shrinkage (`Rhaister-O`):
   - Per-gene diagonal ridge mapping baseline control expression `x_ctrl_g` to residual reactivity
     `w_g * x_ctrl_g + b_g` (handles unseen cell lines `c*` smoothly).
   - Optional dual-space kernel ridge mapping perturbation features `v_pert` onto `u_t`
     (handles unseen perturbations `t*` in single-line Tier 1 `SW 900` CV & Tier 2 LOSO/LOCO).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from cellgemma_lusc.baselines.cv_splits import (
    make_tier1_drug_disjoint_folds,
    make_tier2_loco_folds,
    make_tier2_loso_folds,
    verify_fold_zero_leakage,
)
from cellgemma_lusc.baselines.residual_mlp import (
    DEFAULT_PERT_EMBED_DIM,
    build_tier1_drug_embeddings,
    build_tier2_perturbation_embeddings,
)
from cellgemma_lusc.data.geo_lusc import Tier2LUSCBundle
from cellgemma_lusc.data.l1000_hcc15 import L1000HCC15AuditBundle
from cellgemma_lusc.data.tahoe_sw900 import TahoeSW900SmokeBundle


@dataclass(frozen=True)
class RhaisterConfig:
    """Regularization and ALS hyperparameters for Rhaister / Rhaister-O."""

    lambda_pert: float = 1.0
    lambda_cell: float = 1.0
    lambda_diag: float = 10.0
    lambda_feat_ridge: float = 10.0
    max_als_iters: int = 30
    tol: float = 1e-5


class RhaisterModel:
    """Two-way ALS (`mu + u_t + v_c`) + Zero-Shot Diagonal Ridge (`Rhaister-O`)."""

    def __init__(self, config: RhaisterConfig = RhaisterConfig()) -> None:
        self.config = config
        self.mu_: np.ndarray | None = None
        self.u_pert_: dict[str, np.ndarray] = {}
        self.v_cell_: dict[str, np.ndarray] = {}
        self.diag_slope_: np.ndarray | None = None
        self.diag_intercept_: np.ndarray | None = None
        self.ctrl_mean_: np.ndarray | None = None
        # Dual kernel ridge for unseen perturbations: u_hat(v*) = K(v*, V_tr) @ alpha
        self._feat_train_: np.ndarray | None = None
        self._feat_dual_coef_: np.ndarray | None = None
        self.n_als_iters_: int = 0

    @staticmethod
    def _norm_key(val: str) -> str:
        return str(val).strip().lower()

    def fit(
        self,
        deltas: np.ndarray,
        cell_lines: Sequence[str],
        perturbations: Sequence[str],
        *,
        ctrl_expr: np.ndarray | None = None,
        pert_embeddings: np.ndarray | None = None,
    ) -> RhaisterModel:
        """Fit two-way ALS `Y_{c,t} ≈ mu + u_t + v_c` + diagonal ridge shrinkage."""
        y = np.asarray(deltas, dtype=np.float64)
        if y.ndim != 2 or y.shape[0] == 0:
            raise ValueError(f"deltas must be 2D non-empty (N, G), got {y.shape}.")
        n_samples, n_genes = y.shape
        if len(cell_lines) != n_samples or len(perturbations) != n_samples:
            raise ValueError("cell_lines and perturbations must match deltas row count.")

        c_keys = [self._norm_key(c) for c in cell_lines]
        t_keys = [self._norm_key(t) for t in perturbations]
        uniq_c = sorted(set(c_keys))
        uniq_t = sorted(set(t_keys))

        c_to_rows: dict[str, list[int]] = {c: [] for c in uniq_c}
        t_to_rows: dict[str, list[int]] = {t: [] for t in uniq_t}
        for i, (ck, tk) in enumerate(zip(c_keys, t_keys)):
            c_to_rows[ck].append(i)
            t_to_rows[tk].append(i)

        mu = np.mean(y, axis=0)
        u_map: dict[str, np.ndarray] = {t: np.zeros(n_genes, dtype=np.float64) for t in uniq_t}
        v_map: dict[str, np.ndarray] = {c: np.zeros(n_genes, dtype=np.float64) for c in uniq_c}

        lam_u = float(self.config.lambda_pert)
        lam_v = float(self.config.lambda_cell)

        u_mat = np.zeros_like(y)
        v_mat = np.zeros_like(y)

        iters_done = 0
        for it in range(int(self.config.max_als_iters)):
            iters_done = it + 1
            prev_mu = mu.copy()

            # 1. Update global intercept mu
            mu = np.mean(y - u_mat - v_mat, axis=0)

            # 2. Update perturbation effects u_t
            if len(uniq_t) > 1:
                for t, rows in t_to_rows.items():
                    resid = y[rows] - mu[None, :] - v_mat[rows]
                    u_map[t] = np.sum(resid, axis=0) / (len(rows) + lam_u)
                mean_u = np.mean(np.stack(list(u_map.values()), axis=0), axis=0)
                mu = mu + mean_u
                for t in uniq_t:
                    u_map[t] = u_map[t] - mean_u
                for i, tk in enumerate(t_keys):
                    u_mat[i] = u_map[tk]

            # 3. Update cell-line effects v_c
            if len(uniq_c) > 1:
                for c, rows in c_to_rows.items():
                    resid = y[rows] - mu[None, :] - u_mat[rows]
                    v_map[c] = np.sum(resid, axis=0) / (len(rows) + lam_v)
                mean_v = np.mean(np.stack(list(v_map.values()), axis=0), axis=0)
                mu = mu + mean_v
                for c in uniq_c:
                    v_map[c] = v_map[c] - mean_v
                for i, ck in enumerate(c_keys):
                    v_mat[i] = v_map[ck]

            if float(np.max(np.abs(mu - prev_mu))) < float(self.config.tol) and it >= 1:
                break

        self.mu_ = mu.astype(np.float32)
        self.u_pert_ = {t: vec.astype(np.float32) for t, vec in u_map.items()}
        self.v_cell_ = {c: vec.astype(np.float32) for c, vec in v_map.items()}
        self.n_als_iters_ = iters_done

        # 4. Zero-shot diagonal ridge shrinkage (Rhaister-O) on per-gene control expression
        if ctrl_expr is not None:
            x = np.asarray(ctrl_expr, dtype=np.float64)
            if x.shape != (n_samples, n_genes):
                raise ValueError(f"ctrl_expr shape {x.shape} != {(n_samples, n_genes)}.")
            resid = y - (mu[None, :] + u_mat + v_mat)
            x_mean = np.mean(x, axis=0)
            r_mean = np.mean(resid, axis=0)
            xc = x - x_mean[None, :]
            rc = resid - r_mean[None, :]
            denom = np.sum(xc * xc, axis=0) + float(self.config.lambda_diag)
            slope = np.sum(xc * rc, axis=0) / np.maximum(denom, 1e-12)
            self.ctrl_mean_ = x_mean.astype(np.float32)
            self.diag_slope_ = slope.astype(np.float32)
            self.diag_intercept_ = r_mean.astype(np.float32)
        else:
            self.ctrl_mean_ = None
            self.diag_slope_ = None
            self.diag_intercept_ = None

        # 5. Optional dual ridge transfer from perturbation embeddings onto ALS u_t (unseen drugs)
        if pert_embeddings is not None and len(uniq_t) >= 2:
            v_all = np.asarray(pert_embeddings, dtype=np.float64)
            # Average embedding per unique seen perturbation
            feat_rows: list[np.ndarray] = []
            u_rows: list[np.ndarray] = []
            for t in uniq_t:
                rows = t_to_rows[t]
                f_mean = np.mean(v_all[rows], axis=0)
                f_norm = float(np.linalg.norm(f_mean))
                if f_norm > 0.0:
                    f_mean = f_mean / f_norm
                feat_rows.append(f_mean)
                u_rows.append(u_map[t])
            f_mat = np.stack(feat_rows, axis=0)  # (T, D)
            u_targ = np.stack(u_rows, axis=0)  # (T, G)
            gram = f_mat @ f_mat.T + float(self.config.lambda_feat_ridge) * np.eye(len(uniq_t))
            dual_coef = np.linalg.solve(gram, u_targ)  # (T, G)
            self._feat_train_ = f_mat.astype(np.float32)
            self._feat_dual_coef_ = dual_coef.astype(np.float32)
        else:
            self._feat_train_ = None
            self._feat_dual_coef_ = None

        return self

    def predict(
        self,
        cell_lines: Sequence[str],
        perturbations: Sequence[str],
        *,
        ctrl_expr: np.ndarray | None = None,
        pert_embeddings: np.ndarray | None = None,
    ) -> np.ndarray:
        """Predict deltas for seen or unseen `(cell_line, perturbation)` pairs."""
        if self.mu_ is None:
            raise RuntimeError("RhaisterModel must be fit before calling predict().")

        n = len(cell_lines)
        if len(perturbations) != n:
            raise ValueError("cell_lines and perturbations lengths must match.")
        g_dim = self.mu_.shape[0]
        preds = np.broadcast_to(self.mu_[None, :], (n, g_dim)).astype(np.float32).copy()

        for i, (cl, pert) in enumerate(zip(cell_lines, perturbations)):
            ck = self._norm_key(cl)
            tk = self._norm_key(pert)

            # Perturbation component u_t (exact if seen, else dual-ridge transfer if embeddings given)
            if tk in self.u_pert_:
                preds[i] += self.u_pert_[tk]
            elif (
                pert_embeddings is not None
                and self._feat_train_ is not None
                and self._feat_dual_coef_ is not None
            ):
                fv = np.asarray(pert_embeddings[i], dtype=np.float32).ravel()
                fnorm = float(np.linalg.norm(fv))
                if fnorm > 0.0:
                    fv = fv / fnorm
                k_vec = fv @ self._feat_train_.T  # (T,)
                preds[i] += (k_vec @ self._feat_dual_coef_).astype(np.float32)

            # Cell-line component v_c (exact if seen, else diagonal ridge shrinkage on x_ctrl)
            if ck in self.v_cell_:
                preds[i] += self.v_cell_[ck]
            elif (
                ctrl_expr is not None
                and self.diag_slope_ is not None
                and self.ctrl_mean_ is not None
                and self.diag_intercept_ is not None
            ):
                xc = np.asarray(ctrl_expr[i], dtype=np.float32) - self.ctrl_mean_
                preds[i] += self.diag_intercept_ + self.diag_slope_ * xc

        return preds


def run_rhaister_tier1_cv(
    bundle: TahoeSW900SmokeBundle,
    *,
    pert_embeddings: np.ndarray | None = None,
    pert_dim: int = DEFAULT_PERT_EMBED_DIM,
    n_splits: int = 5,
    seed: int = 42,
    config: RhaisterConfig = RhaisterConfig(),
) -> dict[str, Any]:
    """Evaluate Rhaister-O under 5-fold drug-disjoint CV on Tier 1 (`SW 900`)."""
    true_deltas = (bundle.pert_expr - bundle.ctrl_expr).astype(np.float32)
    n_samples, n_genes = true_deltas.shape
    cell_lines = ["SW 900"] * n_samples

    if pert_embeddings is None:
        pert_emb, _ = build_tier1_drug_embeddings(bundle, pert_dim=pert_dim)
    else:
        pert_emb = np.asarray(pert_embeddings, dtype=np.float32)

    folds = make_tier1_drug_disjoint_folds(bundle.drug_names, n_splits=n_splits, seed=seed)
    oof_preds = np.zeros((n_samples, n_genes), dtype=np.float32)

    for fold in folds:
        verify_fold_zero_leakage(fold, drugs=bundle.drug_names, check_drug=True)
        model = RhaisterModel(config=config).fit(
            deltas=true_deltas[fold.train_idx],
            cell_lines=[cell_lines[int(i)] for i in fold.train_idx],
            perturbations=[bundle.drug_names[int(i)] for i in fold.train_idx],
            ctrl_expr=bundle.ctrl_expr[fold.train_idx],
            pert_embeddings=pert_emb[fold.train_idx],
        )
        oof_preds[fold.test_idx] = model.predict(
            cell_lines=[cell_lines[int(i)] for i in fold.test_idx],
            perturbations=[bundle.drug_names[int(i)] for i in fold.test_idx],
            ctrl_expr=bundle.ctrl_expr[fold.test_idx],
            pert_embeddings=pert_emb[fold.test_idx],
        )

    return {
        "pred_deltas": oof_preds,
        "true_deltas": true_deltas,
        "drug_names": list(bundle.drug_names),
        "folds": folds,
    }


def run_rhaister_tier2_cv(
    bundle: Tier2LUSCBundle,
    *,
    cv_scheme: str = "loso",
    pert_embeddings: np.ndarray | None = None,
    pert_dim: int = DEFAULT_PERT_EMBED_DIM,
    drug_fp_cache_path: str | None = None,
    esm2_cache_path: str | None = None,
    external_reference: Mapping[str, Any] | None = None,
    also_exclude_same_study: bool = True,
    also_exclude_same_cell_line: bool = False,
    config: RhaisterConfig = RhaisterConfig(),
) -> dict[str, Any]:
    """Run strictly leakage-free LOSO/LOCO Rhaister-O CV on Tier 2 unseen LUSC contrasts.

    When `external_reference` (e.g., Tahoe-100M `SW 900` seen-drug profiles for `Palbociclib`,
    `Trametinib`, `Sapanisertib`) is supplied with keys `deltas`, `cell_lines`, `perturbations`,
    and optional `ctrl_expr`/`pert_embeddings`, appends those external seen-training rows to each
    fold's training set (never touching held-out Tier 2 studies or lines!) so seen drugs benefit
    from exact ALS `u_t` transfer into unseen LUSC lines.
    """
    scheme = cv_scheme.strip().lower()
    ctrl_mat = bundle.ctrl_log2_cpm_matrix()
    true_deltas = bundle.delta_lfc_matrix()
    accessions = [c.accession for c in bundle.contrasts]
    cell_lines = [c.cell_line for c in bundle.contrasts]
    perturbations = [c.perturbation for c in bundle.contrasts]
    n_samples, n_genes = true_deltas.shape

    if pert_embeddings is None:
        pert_emb, _ = build_tier2_perturbation_embeddings(
            bundle.contrasts,
            pert_dim=pert_dim,
            drug_fp_cache_path=drug_fp_cache_path,
            esm2_cache_path=esm2_cache_path,
        )
    else:
        pert_emb = np.asarray(pert_embeddings, dtype=np.float32)

    if scheme == "loso":
        folds = make_tier2_loso_folds(
            bundle.contrasts,
            also_exclude_same_cell_line=also_exclude_same_cell_line,
        )
        check_study, check_line = True, also_exclude_same_cell_line
    elif scheme == "loco":
        folds = make_tier2_loco_folds(
            bundle.contrasts,
            also_exclude_same_study=also_exclude_same_study,
        )
        check_study, check_line = also_exclude_same_study, True
    else:
        raise ValueError(f"Unsupported cv_scheme {cv_scheme!r} (expected 'loso' or 'loco').")

    oof_preds = np.zeros((n_samples, n_genes), dtype=np.float32)
    covered = np.zeros(n_samples, dtype=bool)

    for fold in folds:
        verify_fold_zero_leakage(
            fold,
            accessions=accessions,
            cell_lines=cell_lines,
            check_study=check_study,
            check_cell_line=check_line,
        )
        tr_deltas = true_deltas[fold.train_idx]
        tr_lines = [cell_lines[int(i)] for i in fold.train_idx]
        tr_perts = [perturbations[int(i)] for i in fold.train_idx]
        tr_ctrl = ctrl_mat[fold.train_idx]
        tr_emb = pert_emb[fold.train_idx]

        if external_reference is not None:
            ext_d = np.asarray(external_reference["deltas"], dtype=np.float32)
            ext_cl = [str(c) for c in external_reference["cell_lines"]]
            ext_pt = [str(p) for p in external_reference["perturbations"]]
            tr_deltas = np.concatenate([tr_deltas, ext_d], axis=0)
            tr_lines = tr_lines + ext_cl
            tr_perts = tr_perts + ext_pt
            if "ctrl_expr" in external_reference and external_reference["ctrl_expr"] is not None:
                tr_ctrl = np.concatenate(
                    [tr_ctrl, np.asarray(external_reference["ctrl_expr"], dtype=np.float32)], axis=0
                )
            else:
                tr_ctrl = None
            if (
                "pert_embeddings" in external_reference
                and external_reference["pert_embeddings"] is not None
            ):
                tr_emb = np.concatenate(
                    [tr_emb, np.asarray(external_reference["pert_embeddings"], dtype=np.float32)],
                    axis=0,
                )
            else:
                tr_emb = None

        model = RhaisterModel(config=config).fit(
            deltas=tr_deltas,
            cell_lines=tr_lines,
            perturbations=tr_perts,
            ctrl_expr=tr_ctrl,
            pert_embeddings=tr_emb,
        )
        oof_preds[fold.test_idx] = model.predict(
            cell_lines=[cell_lines[int(i)] for i in fold.test_idx],
            perturbations=[perturbations[int(i)] for i in fold.test_idx],
            ctrl_expr=ctrl_mat[fold.test_idx] if tr_ctrl is not None else None,
            pert_embeddings=pert_emb[fold.test_idx] if tr_emb is not None else None,
        )
        covered[fold.test_idx] = True

    return {
        "cv_scheme": scheme,
        "pred_deltas": oof_preds,
        "true_deltas": true_deltas,
        "covered_mask": covered,
        "contrast_ids": bundle.contrast_ids,
        "folds": folds,
    }


def run_rhaister_hcc15_audit_cv(
    l1000_bundle: L1000HCC15AuditBundle,
    pert_embeddings: np.ndarray,
    *,
    n_splits: int = 5,
    seed: int = 42,
    config: RhaisterConfig = RhaisterConfig(),
) -> dict[str, Any]:
    """Run compound-disjoint CV for Rhaister-O on the quarantined `HCC15` L1000 audit arm."""
    if not l1000_bundle.quarantined_audit_arm:
        raise ValueError("Expected quarantined HCC15 L1000 audit bundle.")
    n_sigs, n_genes = l1000_bundle.modz_matrix.shape
    folds = make_tier1_drug_disjoint_folds(l1000_bundle.pert_inames, n_splits=n_splits, seed=seed)
    oof_preds = np.zeros((n_sigs, n_genes), dtype=np.float32)
    cell_lines = [l1000_bundle.cell_id] * n_sigs

    for fold in folds:
        verify_fold_zero_leakage(fold, drugs=l1000_bundle.pert_inames, check_drug=True)
        model = RhaisterModel(config=config).fit(
            deltas=l1000_bundle.modz_matrix[fold.train_idx],
            cell_lines=[cell_lines[int(i)] for i in fold.train_idx],
            perturbations=[l1000_bundle.pert_inames[int(i)] for i in fold.train_idx],
            pert_embeddings=pert_embeddings[fold.train_idx],
        )
        oof_preds[fold.test_idx] = model.predict(
            cell_lines=[cell_lines[int(i)] for i in fold.test_idx],
            perturbations=[l1000_bundle.pert_inames[int(i)] for i in fold.test_idx],
            pert_embeddings=pert_embeddings[fold.test_idx],
        )

    return {
        "quarantined_audit_arm": True,
        "pred_deltas": oof_preds,
        "true_deltas": l1000_bundle.modz_matrix,
        "sig_ids": list(l1000_bundle.sig_ids),
        "measured_mask": l1000_bundle.measured_mask,
        "folds": folds,
    }
