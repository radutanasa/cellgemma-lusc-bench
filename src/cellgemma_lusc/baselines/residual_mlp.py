"""Baseline B3: CellGemma Sec. M.3.2 / Fig. A.8 Residual MLP with identical mean-shift prior.

Architecture:
    `[x_ctrl || v_pert]` -> `Linear(G + D_pert, 1024) -> ReLU -> Linear(1024, 1024) -> ReLU -> Linear(1024, G)`
predicting residual `delta_res = delta_true - prior_delta` under MSE loss with AdamW and
inner-validation early stopping (CPU and GPU compatible).

Supports:
- Tier 1 (`SW 900` 100 drugs, 5-fold drug-disjoint CV for Gate 3 parity verification)
- Tier 2 (`tier2_lusc_contrasts.npz`, strictly leakage-free LOSO & LOCO CV)
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from cellgemma_lusc.baselines.cv_splits import (
    make_tier1_drug_disjoint_folds,
    make_tier2_loco_folds,
    make_tier2_loso_folds,
    verify_fold_zero_leakage,
)
from cellgemma_lusc.data.geo_lusc import Tier2ContrastRecord, Tier2LUSCBundle
from cellgemma_lusc.data.tahoe_sw900 import TahoeSW900SmokeBundle
from cellgemma_lusc.features.perturbations import (
    compute_morgan_fingerprint,
    load_cached_embeddings,
    load_cached_fingerprints,
    resolve_drug_smiles,
)

DEFAULT_PERT_EMBED_DIM = 2560
DEFAULT_HIDDEN_DIM = 1024


@dataclass(frozen=True)
class ResidualMLPConfig:
    """Hyperparameters for CellGemma Sec. M.3.2 Residual MLP baseline."""

    hidden_dim: int = DEFAULT_HIDDEN_DIM
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 32
    max_epochs: int = 100
    early_stopping_patience: int = 10
    val_fraction: float = 0.2
    dropout: float = 0.0
    seed: int = 42
    device: str = "auto"


class ResidualMLP(nn.Module):
    """Exact CellGemma Sec. M.3.2 Residual MLP: `[x_ctrl || v_pert] -> 1024 -> 1024 -> G`."""

    def __init__(
        self,
        n_genes: int,
        pert_dim: int,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_genes = int(n_genes)
        self.pert_dim = int(pert_dim)
        self.hidden_dim = int(hidden_dim)

        layers: list[nn.Module] = [
            nn.Linear(self.n_genes + self.pert_dim, self.hidden_dim),
            nn.ReLU(),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout(float(dropout)))
        layers.extend(
            [
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.ReLU(),
            ]
        )
        if dropout > 0.0:
            layers.append(nn.Dropout(float(dropout)))
        layers.append(nn.Linear(self.hidden_dim, self.n_genes))
        self.net = nn.Sequential(*layers)

    def forward(self, x_ctrl: torch.Tensor, v_pert: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([x_ctrl, v_pert], dim=1)
        return self.net(inp)


# ---------------------------------------------------------------------------
# Perturbation Embedding Builders (RDKit Morgan + ESM-2 + Deterministic Fallbacks)
# ---------------------------------------------------------------------------


def _resize_or_pad_vector(vec: np.ndarray, target_dim: int) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).ravel()
    if arr.shape[0] == target_dim:
        return arr
    if arr.shape[0] < target_dim:
        out = np.zeros(target_dim, dtype=np.float32)
        out[: arr.shape[0]] = arr
        return out
    return arr[:target_dim].copy()


def smiles_to_fingerprint(
    smiles: str,
    *,
    n_bits: int = DEFAULT_PERT_EMBED_DIM,
    radius: int = 2,
) -> tuple[np.ndarray, str]:
    """Compute an RDKit Morgan fingerprint or deterministic SMILES n-gram hashed fallback.

    Returns `(vector_float32, backend_name)` where `backend_name` is `'rdkit_morgan'` or
    `'hashed_smiles_fallback'`.
    """
    cleaned = str(smiles).strip()
    if not cleaned:
        return np.zeros(n_bits, dtype=np.float32), "empty_smiles"

    try:
        fp = compute_morgan_fingerprint(cleaned, radius=radius, n_bits=n_bits)
        return fp.astype(np.float32), "rdkit_morgan"
    except ImportError:
        pass
    except ValueError:
        pass

    # Deterministic RDKit-free fallback: SHA-256 character 1..4-gram binary fingerprint
    vec = np.zeros(n_bits, dtype=np.float32)
    padded = f"^{cleaned}$"
    for gram_len in (1, 2, 3, 4):
        for i in range(max(0, len(padded) - gram_len + 1)):
            gram = padded[i : i + gram_len].encode("utf-8")
            digest = hashlib.sha256(gram).digest()
            bit = int.from_bytes(digest[:4], "little") % n_bits
            vec[bit] = 1.0
    return vec, "hashed_smiles_fallback"


def deterministic_gene_fallback_embedding(
    gene_symbol: str,
    *,
    dim: int = DEFAULT_PERT_EMBED_DIM,
) -> np.ndarray:
    """Deterministic unit-norm fallback embedding for genetic/cytokine targets when ESM-2 is absent."""
    sym = str(gene_symbol).strip().upper()
    seed_bytes = hashlib.sha256(f"cellgemma-lusc-gene::{sym}".encode("utf-8")).digest()
    seed = int.from_bytes(seed_bytes[:8], "little")
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(dim).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec


def build_tier1_drug_embeddings(
    bundle: TahoeSW900SmokeBundle,
    *,
    pert_dim: int = DEFAULT_PERT_EMBED_DIM,
    radius: int = 2,
) -> tuple[np.ndarray, list[str]]:
    """Build `(N_drugs, pert_dim)` Morgan/fallback fingerprint matrix for Tier 1 `SW 900` drugs."""
    vecs: list[np.ndarray] = []
    backends: list[str] = []
    for smi in bundle.smiles:
        fp, backend = smiles_to_fingerprint(smi, n_bits=pert_dim, radius=radius)
        vecs.append(fp)
        backends.append(backend)
    mat = (
        np.stack(vecs, axis=0).astype(np.float32)
        if vecs
        else np.zeros((0, pert_dim), dtype=np.float32)
    )
    return mat, backends


def build_tier2_perturbation_embeddings(
    contrasts: Sequence[Tier2ContrastRecord],
    *,
    pert_dim: int = DEFAULT_PERT_EMBED_DIM,
    drug_fp_cache_path: str | Path | None = None,
    esm2_cache_path: str | Path | None = None,
    radius: int = 2,
) -> tuple[np.ndarray, list[str]]:
    """Build unified `(N_contrasts, pert_dim)` embeddings for all Tier 2 drug & genetic modalities.

    Uses cached RDKit Morgan fingerprints and cached ESM-2 3B protein embeddings whenever present,
    falling back gracefully to live RDKit or deterministic hashed embeddings when offline.
    """
    cached_fps: dict[str, np.ndarray] = {}
    if drug_fp_cache_path is not None and Path(drug_fp_cache_path).is_file():
        fp_data = load_cached_fingerprints(drug_fp_cache_path)
        for name, row in zip(fp_data["drug_names"], fp_data["fingerprints"]):
            cached_fps[str(name).strip().lower()] = _resize_or_pad_vector(row, pert_dim)

    cached_esm2: dict[str, np.ndarray] = {}
    if esm2_cache_path is not None and Path(esm2_cache_path).is_file():
        esm_data = load_cached_embeddings(esm2_cache_path)
        for sym, row in zip(esm_data["gene_symbols"], esm_data["embeddings"]):
            vec = _resize_or_pad_vector(row, pert_dim)
            norm = float(np.linalg.norm(vec))
            cached_esm2[str(sym).strip().upper()] = vec / norm if norm > 0.0 else vec

    vecs: list[np.ndarray] = []
    sources: list[str] = []

    for rec in contrasts:
        ptype = str(rec.perturbation_type).strip().lower()
        pert = str(rec.perturbation).strip()

        if ptype in ("drug", "drug_combo"):
            key_lower = pert.lower()
            if key_lower in cached_fps:
                vecs.append(cached_fps[key_lower])
                sources.append("cached_morgan")
                continue

            try:
                canon, smis = resolve_drug_smiles(pert)
            except KeyError:
                canon, smis = pert, [pert]
            if canon.lower() in cached_fps:
                vecs.append(cached_fps[canon.lower()])
                sources.append("cached_morgan")
                continue

            comp_vecs: list[np.ndarray] = []
            comp_backends: set[str] = set()
            for s in smis:
                fp, b = smiles_to_fingerprint(s, n_bits=pert_dim, radius=radius)
                comp_vecs.append(fp)
                comp_backends.add(b)
            avg_vec = np.mean(np.stack(comp_vecs, axis=0), axis=0).astype(np.float32)
            vecs.append(avg_vec)
            sources.append("+".join(sorted(comp_backends)))
        else:
            sym = pert.upper()
            if sym in cached_esm2:
                vecs.append(cached_esm2[sym])
                sources.append("cached_esm2")
            else:
                vecs.append(deterministic_gene_fallback_embedding(sym, dim=pert_dim))
                sources.append("deterministic_gene_fallback")

    mat = (
        np.stack(vecs, axis=0).astype(np.float32)
        if vecs
        else np.zeros((0, pert_dim), dtype=np.float32)
    )
    return mat, sources


# ---------------------------------------------------------------------------
# Training & Strictly Leakage-Free CV Runners
# ---------------------------------------------------------------------------


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def fit_residual_mlp(
    train_ctrl: np.ndarray,
    train_pert_emb: np.ndarray,
    train_true_delta: np.ndarray,
    train_prior_delta: np.ndarray,
    *,
    val_data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    config: ResidualMLPConfig = ResidualMLPConfig(),
) -> tuple[ResidualMLP, dict[str, Any]]:
    """Train `ResidualMLP` to predict `true_delta - prior_delta` with AdamW + MSE early stopping."""
    torch.manual_seed(int(config.seed))
    np.random.seed(int(config.seed))
    dev = _resolve_device(config.device)

    x_tr = torch.as_tensor(train_ctrl, dtype=torch.float32)
    v_tr = torch.as_tensor(train_pert_emb, dtype=torch.float32)
    y_tr = torch.as_tensor(train_true_delta - train_prior_delta, dtype=torch.float32)

    n_train, n_genes = x_tr.shape
    pert_dim = v_tr.shape[1]
    if n_train == 0:
        raise ValueError("ResidualMLP requires at least 1 training sample.")

    model = ResidualMLP(
        n_genes=n_genes,
        pert_dim=pert_dim,
        hidden_dim=config.hidden_dim,
        dropout=config.dropout,
    ).to(dev)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.lr),
        weight_decay=float(config.weight_decay),
    )
    loss_fn = nn.MSELoss()

    has_val = val_data is not None and len(val_data[0]) > 0
    if has_val:
        assert val_data is not None
        x_va = torch.as_tensor(val_data[0], dtype=torch.float32, device=dev)
        v_va = torch.as_tensor(val_data[1], dtype=torch.float32, device=dev)
        y_va = torch.as_tensor(val_data[2] - val_data[3], dtype=torch.float32, device=dev)

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    no_improve = 0
    bs = max(1, min(int(config.batch_size), n_train))

    for epoch in range(int(config.max_epochs)):
        model.train()
        perm = torch.randperm(n_train)
        batch_losses: list[float] = []
        for start in range(0, n_train, bs):
            idx = perm[start : start + bs]
            bx = x_tr[idx].to(dev)
            bv = v_tr[idx].to(dev)
            by = y_tr[idx].to(dev)

            optimizer.zero_grad(set_to_none=True)
            pred_res = model(bx, bv)
            loss = loss_fn(pred_res, by)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach().cpu().item()))

        history["train_loss"].append(float(np.mean(batch_losses)))

        if has_val:
            model.eval()
            with torch.no_grad():
                v_pred = model(x_va, v_va)
                v_loss = float(loss_fn(v_pred, y_va).detach().cpu().item())
            history["val_loss"].append(v_loss)
            if v_loss < best_val - 1e-7:
                best_val = v_loss
                best_state = {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
                best_epoch = epoch + 1
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= int(config.early_stopping_patience):
                    break

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
    model.eval()
    return model, {
        "history": history,
        "best_epoch": best_epoch if best_state is not None else len(history["train_loss"]),
        "best_val_loss": best_val if best_state is not None else None,
        "device": str(dev),
    }


def predict_residual_mlp(
    model: ResidualMLP,
    ctrl_expr: np.ndarray,
    pert_emb: np.ndarray,
    prior_delta: np.ndarray,
    *,
    device: str = "auto",
) -> np.ndarray:
    """Predict full perturbation deltas `prior_delta + ResidualMLP(x_ctrl, v_pert)`."""
    dev = _resolve_device(device)
    model = model.to(dev)
    model.eval()
    with torch.no_grad():
        x = torch.as_tensor(ctrl_expr, dtype=torch.float32, device=dev)
        v = torch.as_tensor(pert_emb, dtype=torch.float32, device=dev)
        res = model(x, v).detach().cpu().numpy()
    return (np.asarray(prior_delta, dtype=np.float32) + res).astype(np.float32)


def _split_inner_train_val(
    train_idx: np.ndarray,
    groups: Sequence[str] | None,
    val_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a deterministic inner train/val split strictly within `train_idx`."""
    n = int(train_idx.size)
    if n < 3 or val_fraction <= 0.0:
        return train_idx, np.zeros((0,), dtype=np.int64)

    rng = np.random.default_rng(int(seed))
    if groups is not None:
        uniq = sorted({str(groups[int(i)]) for i in train_idx})
        if len(uniq) >= 3:
            n_val_g = max(1, int(round(len(uniq) * val_fraction)))
            n_val_g = min(n_val_g, len(uniq) - 1)
            perm_g = list(uniq)
            rng.shuffle(perm_g)
            val_groups = set(perm_g[:n_val_g])
            inner_val = np.array(
                [int(i) for i in train_idx if str(groups[int(i)]) in val_groups], dtype=np.int64
            )
            inner_tr = np.array(
                [int(i) for i in train_idx if str(groups[int(i)]) not in val_groups], dtype=np.int64
            )
            if inner_tr.size >= 2 and inner_val.size >= 1:
                return inner_tr, inner_val

    perm = rng.permutation(n)
    n_val = max(1, int(round(n * val_fraction)))
    n_val = min(n_val, n - 1)
    return train_idx[perm[n_val:]], train_idx[perm[:n_val]]


def run_residual_mlp_tier1_cv(
    bundle: TahoeSW900SmokeBundle,
    *,
    mean_delta_global: Mapping[str, float] | np.ndarray | None = None,
    pert_embeddings: np.ndarray | None = None,
    pert_dim: int = DEFAULT_PERT_EMBED_DIM,
    n_splits: int = 5,
    config: ResidualMLPConfig = ResidualMLPConfig(),
) -> dict[str, Any]:
    """Run 5-fold drug-disjoint CV for Residual MLP on Tier 1 (`SW 900`) to verify Gate 3 parity."""
    true_deltas = (bundle.pert_expr - bundle.ctrl_expr).astype(np.float32)
    n_samples, n_genes = true_deltas.shape

    if pert_embeddings is None:
        pert_emb, emb_backends = build_tier1_drug_embeddings(bundle, pert_dim=pert_dim)
    else:
        pert_emb = np.asarray(pert_embeddings, dtype=np.float32)
        emb_backends = ["provided"] * n_samples

    fixed_prior: np.ndarray | None = None
    if mean_delta_global is not None:
        if isinstance(mean_delta_global, np.ndarray):
            mvec = np.asarray(mean_delta_global, dtype=np.float32).ravel()
        else:
            upper_map = {str(k).upper(): float(v) for k, v in mean_delta_global.items()}
            mvec = np.array([upper_map.get(g.upper(), 0.0) for g in bundle.genes], dtype=np.float32)
        fixed_prior = (np.maximum(0.0, bundle.ctrl_expr + mvec[None, :]) - bundle.ctrl_expr).astype(
            np.float32
        )

    folds = make_tier1_drug_disjoint_folds(bundle.drug_names, n_splits=n_splits, seed=config.seed)
    oof_preds = np.zeros((n_samples, n_genes), dtype=np.float32)
    fold_logs: list[dict[str, Any]] = []

    for f_num, fold in enumerate(folds):
        verify_fold_zero_leakage(fold, drugs=bundle.drug_names, check_drug=True)
        tr_idx, va_idx = _split_inner_train_val(
            fold.train_idx,
            groups=bundle.drug_names,
            val_fraction=config.val_fraction,
            seed=config.seed + f_num,
        )

        if fixed_prior is not None:
            prior_tr = fixed_prior[tr_idx]
            prior_va = fixed_prior[va_idx]
            prior_te = fixed_prior[fold.test_idx]
        else:
            fold_mean = np.mean(true_deltas[tr_idx], axis=0).astype(np.float32)
            prior_tr = np.broadcast_to(fold_mean[None, :], (tr_idx.size, n_genes)).copy()
            prior_va = np.broadcast_to(fold_mean[None, :], (va_idx.size, n_genes)).copy()
            prior_te = np.broadcast_to(fold_mean[None, :], (fold.test_idx.size, n_genes)).copy()

        val_tuple = (
            (bundle.ctrl_expr[va_idx], pert_emb[va_idx], true_deltas[va_idx], prior_va)
            if va_idx.size > 0
            else None
        )
        fold_cfg = ResidualMLPConfig(
            hidden_dim=config.hidden_dim,
            lr=config.lr,
            weight_decay=config.weight_decay,
            batch_size=config.batch_size,
            max_epochs=config.max_epochs,
            early_stopping_patience=config.early_stopping_patience,
            val_fraction=config.val_fraction,
            dropout=config.dropout,
            seed=config.seed + f_num,
            device=config.device,
        )
        model, fit_info = fit_residual_mlp(
            bundle.ctrl_expr[tr_idx],
            pert_emb[tr_idx],
            true_deltas[tr_idx],
            prior_tr,
            val_data=val_tuple,
            config=fold_cfg,
        )
        oof_preds[fold.test_idx] = predict_residual_mlp(
            model,
            bundle.ctrl_expr[fold.test_idx],
            pert_emb[fold.test_idx],
            prior_te,
            device=config.device,
        )
        fold_logs.append(
            {
                "fold_id": fold.fold_id,
                "n_train": int(tr_idx.size),
                "n_val": int(va_idx.size),
                "n_test": int(fold.test_idx.size),
                "best_epoch": fit_info["best_epoch"],
                "best_val_loss": fit_info["best_val_loss"],
            }
        )

    return {
        "pred_deltas": oof_preds,
        "true_deltas": true_deltas,
        "drug_names": list(bundle.drug_names),
        "folds": folds,
        "fold_logs": fold_logs,
        "embedding_backends": sorted(set(emb_backends)),
    }


def run_residual_mlp_tier2_cv(
    bundle: Tier2LUSCBundle,
    *,
    cv_scheme: str = "loso",
    pert_embeddings: np.ndarray | None = None,
    pert_dim: int = DEFAULT_PERT_EMBED_DIM,
    drug_fp_cache_path: str | Path | None = None,
    esm2_cache_path: str | Path | None = None,
    mean_delta_global: Mapping[str, float] | np.ndarray | None = None,
    also_exclude_same_study: bool = True,
    also_exclude_same_cell_line: bool = False,
    config: ResidualMLPConfig = ResidualMLPConfig(),
) -> dict[str, Any]:
    """Run strictly leakage-free LOSO or LOCO Residual MLP CV on Tier 2 unseen LUSC contrasts."""
    scheme = cv_scheme.strip().lower()
    ctrl_mat = bundle.ctrl_log2_cpm_matrix()
    true_deltas = bundle.delta_lfc_matrix()
    accessions = [c.accession for c in bundle.contrasts]
    cell_lines = [c.cell_line for c in bundle.contrasts]
    n_samples, n_genes = true_deltas.shape

    if pert_embeddings is None:
        pert_emb, emb_sources = build_tier2_perturbation_embeddings(
            bundle.contrasts,
            pert_dim=pert_dim,
            drug_fp_cache_path=drug_fp_cache_path,
            esm2_cache_path=esm2_cache_path,
        )
    else:
        pert_emb = np.asarray(pert_embeddings, dtype=np.float32)
        emb_sources = ["provided"] * n_samples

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

    fixed_prior_vec: np.ndarray | None = None
    if mean_delta_global is not None:
        if isinstance(mean_delta_global, np.ndarray):
            fixed_prior_vec = np.asarray(mean_delta_global, dtype=np.float32).ravel()
        else:
            upper_map = {str(k).upper(): float(v) for k, v in mean_delta_global.items()}
            fixed_prior_vec = np.array(
                [upper_map.get(g.upper(), 0.0) for g in bundle.genes], dtype=np.float32
            )

    oof_preds = np.zeros((n_samples, n_genes), dtype=np.float32)
    covered = np.zeros(n_samples, dtype=bool)
    fold_logs: list[dict[str, Any]] = []

    for f_num, fold in enumerate(folds):
        verify_fold_zero_leakage(
            fold,
            accessions=accessions,
            cell_lines=cell_lines,
            check_study=check_study,
            check_cell_line=check_line,
        )
        inner_groups = accessions if scheme == "loso" else cell_lines
        tr_idx, va_idx = _split_inner_train_val(
            fold.train_idx,
            groups=inner_groups,
            val_fraction=config.val_fraction,
            seed=config.seed + f_num,
        )

        # Strictly compute fold-internal prior from inner training indices ONLY (zero test leakage)
        if fixed_prior_vec is not None:
            fold_prior_vec = fixed_prior_vec
        else:
            fold_prior_vec = np.mean(true_deltas[tr_idx], axis=0).astype(np.float32)

        prior_tr = np.broadcast_to(fold_prior_vec[None, :], (tr_idx.size, n_genes)).copy()
        prior_va = np.broadcast_to(fold_prior_vec[None, :], (va_idx.size, n_genes)).copy()
        prior_te = np.broadcast_to(fold_prior_vec[None, :], (fold.test_idx.size, n_genes)).copy()

        val_tuple = (
            (ctrl_mat[va_idx], pert_emb[va_idx], true_deltas[va_idx], prior_va)
            if va_idx.size > 0
            else None
        )
        fold_cfg = ResidualMLPConfig(
            hidden_dim=config.hidden_dim,
            lr=config.lr,
            weight_decay=config.weight_decay,
            batch_size=config.batch_size,
            max_epochs=config.max_epochs,
            early_stopping_patience=config.early_stopping_patience,
            val_fraction=config.val_fraction,
            dropout=config.dropout,
            seed=config.seed + f_num,
            device=config.device,
        )
        model, fit_info = fit_residual_mlp(
            ctrl_mat[tr_idx],
            pert_emb[tr_idx],
            true_deltas[tr_idx],
            prior_tr,
            val_data=val_tuple,
            config=fold_cfg,
        )
        oof_preds[fold.test_idx] = predict_residual_mlp(
            model,
            ctrl_mat[fold.test_idx],
            pert_emb[fold.test_idx],
            prior_te,
            device=config.device,
        )
        covered[fold.test_idx] = True
        fold_logs.append(
            {
                "fold_id": fold.fold_id,
                "held_out": list(fold.held_out_groups),
                "n_train": int(tr_idx.size),
                "n_val": int(va_idx.size),
                "n_test": int(fold.test_idx.size),
                "best_epoch": fit_info["best_epoch"],
                "best_val_loss": fit_info["best_val_loss"],
                "train_studies": sorted({accessions[int(i)] for i in fold.train_idx}),
                "test_studies": sorted({accessions[int(i)] for i in fold.test_idx}),
                "train_cell_lines": sorted({cell_lines[int(i)] for i in fold.train_idx}),
                "test_cell_lines": sorted({cell_lines[int(i)] for i in fold.test_idx}),
            }
        )

    return {
        "cv_scheme": scheme,
        "pred_deltas": oof_preds,
        "true_deltas": true_deltas,
        "covered_mask": covered,
        "contrast_ids": bundle.contrast_ids,
        "folds": folds,
        "fold_logs": fold_logs,
        "embedding_sources": sorted(set(emb_sources)),
    }
