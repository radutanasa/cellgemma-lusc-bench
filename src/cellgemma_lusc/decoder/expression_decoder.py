"""Exact Stage 2 CellGemma `ExpressionDecoder` matching `google/cellgemma-e4b` safetensors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import safetensors.torch
import torch
from huggingface_hub import hf_hub_download
from torch import nn

DEFAULT_MODEL_ID = "google/cellgemma-e4b"
DEFAULT_INPUT_DIM = 12
DEFAULT_HIDDEN_DIMS: tuple[int, ...] = (32, 32, 32)

# Verified 18 state-dict keys from google/cellgemma-e4b/decoders/tahoe/model.safetensors
EXPECTED_SAFETENSORS_KEYS: frozenset[str] = frozenset(
    {
        "bn0.bias",
        "bn0.num_batches_tracked",
        "bn0.running_mean",
        "bn0.running_var",
        "bn0.weight",
        "mlp.0.bias",
        "mlp.0.num_batches_tracked",
        "mlp.0.running_mean",
        "mlp.0.running_var",
        "mlp.0.weight",
        "mlp.1.bias",
        "mlp.1.weight",
        "mlp.3.bias",
        "mlp.3.weight",
        "mlp.5.bias",
        "mlp.5.weight",
        "mlp.7.bias",
        "mlp.7.weight",
    }
)

# 8-dim task one-hot slots verified against pretrained `bn0.running_mean[4:12]` across
# `tahoe`, `k562`, `l1000`, and `tisch`:
# - Index 7 (`[0]*7 + [1]`) is officially verified as `mean_global` (README.md, engine.py, gemma.ai).
# - Indices 0, 1, 2 (plus index 3 in `tisch`) are the other trained slots (~0.25 each), while
#   indices 4, 5, 6 have running_mean=0.0, running_var=0.0 across all audited pretrained decoders.
# - DeepMind has not published the exact mapping of indices 0..2 for pretrained decoders; therefore
#   only `mean_global` is verified for pretrained reconstruction, while indices 0..2 are reserved
#   for custom-trained LUSC decoders (`train_expression_decoder`).
VERIFIED_PRETRAINED_TASK_MODES: frozenset[str] = frozenset({"mean_global"})

TASK_ONE_HOT: dict[str, list[float]] = {
    "unconditioned": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "mean_cell_line": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "mean_perturbation": [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "mean_global": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
}


def _resolve_task_one_hot(prior_mode: str) -> tuple[float, ...]:
    key = str(prior_mode).strip().lower()
    if key == "no_prior":
        key = "unconditioned"
    elif key == "mean_pert":
        key = "mean_perturbation"
    if key not in TASK_ONE_HOT:
        raise ValueError(f"Unsupported prior_mode {prior_mode!r}; expected one of {sorted(TASK_ONE_HOT)}.")
    return tuple(TASK_ONE_HOT[key])


def task_one_hot(prior_mode: str) -> tuple[float, ...]:
    """Return the 8-dim task one-hot tuple for a supported `prior_mode`."""
    return _resolve_task_one_hot(prior_mode)


def validate_decoder_task_one_hot(
    decoder: ExpressionDecoder,
    one_hot: Sequence[float],
    *,
    var_atol: float = 1e-12,
    mean_atol: float = 1e-3,
) -> None:
    """Fail loudly if an eval-mode `ExpressionDecoder` queries a dead untrained `BatchNorm1d` task slot.

    In `BatchNorm1d` eval mode (`eps=1e-5`), passing an active `1.0` into an untrained slot whose
    `running_mean == 0.0` and `running_var == 0.0` (e.g., `oh[4..6]` on pretrained `tisch`/`tahoe`
    decoders) divides by `sqrt(1e-5)` (`~316x`), exploding activations and inverting `-GENE` signs.
    Single-task custom decoders trained with constant `1.0` in their active slot have
    `running_mean ~= 1.0`, so `|val - running_mean| <= mean_atol` passes cleanly.
    """
    oh = [float(x) for x in one_hot]
    if len(oh) != 8:
        raise ValueError(f"task_one_hot must have length 8, got {len(oh)}.")
    if decoder.training:
        return
    running_var = getattr(decoder.bn0, "running_var", None)
    running_mean = getattr(decoder.bn0, "running_mean", None)
    if running_var is None or running_mean is None or running_var.numel() < 12 or running_mean.numel() < 12:
        return
    for slot_idx, val in enumerate(oh):
        if abs(val) <= 0.0:
            continue
        bn_idx = 4 + slot_idx
        slot_var = float(running_var[bn_idx].item())
        slot_mean = float(running_mean[bn_idx].item())
        if (not np.isfinite(slot_var) or slot_var <= var_atol) and abs(val - slot_mean) > mean_atol:
            raise ValueError(
                f"Active task_one_hot slot oh[{slot_idx}] (bn0[{bn_idx}]) targets an untrained/dead "
                f"BatchNorm1d feature (running_mean={slot_mean:.3e}, running_var={slot_var:.3e} <= {var_atol:.1e}). "
                "Use a trained task slot (e.g., task_one_hot('unconditioned') = oh[0] or task_one_hot('mean_global') = oh[7])."
            )


class ExpressionDecoder(nn.Module):
    """Exact Stage 2 MLP reconstructing continuous residual expression deltas.

    Matches `google/cellgemma-e4b` (`README.md` & `spaces/google/cellgemma/engine.py`)
    verbatim so pretrained `decoders/<name>/model.safetensors` files load with
    `strict=True` and zero key mismatches:
    - `self.bn0 = nn.BatchNorm1d(input_dim + 1)` shared as `self.mlp[0]`
    - 3 hidden `Linear(d, 32) + ReLU` layers + `Linear(32, 1)` output head
    - Parameter count: **2,593 Linear + 26 BatchNorm1d(13) affine = 2,619 trainable params**
    - Non-negative exponential soft-clamp (Eq. M.9) guaranteeing `baseline + delta >= 0`.
    """

    def __init__(
        self,
        input_dim: int = DEFAULT_INPUT_DIM,
        hidden_dims: Sequence[int] = DEFAULT_HIDDEN_DIMS,
        max_exp_arg: float = 88.0,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dims = [int(h) for h in hidden_dims]
        self.max_exp_arg = float(max_exp_arg)

        self.bn0 = nn.BatchNorm1d(self.input_dim + 1)
        layers: list[nn.Module] = [self.bn0]
        d = self.input_dim + 1
        for h in self.hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(
        self,
        features: torch.Tensor,
        control_expression: torch.Tensor,
    ) -> torch.Tensor:
        """Predict continuous residual deltas given 12-dim gene features and baseline expression."""
        if not self.training and features.ndim == 2 and features.shape[0] > 0 and features.shape[1] >= 12:
            active_slots = features[:, 4:12].detach().abs().amax(dim=0).cpu().tolist()
            validate_decoder_task_one_hot(self, active_slots)
        eps = 1e-6
        ctrl = control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def count_parameters(decoder: ExpressionDecoder) -> dict[str, int]:
    """Return exact breakdown of Linear, BatchNorm1d affine, and total trainable parameters."""
    linear_params = sum(
        p.numel()
        for module in decoder.modules()
        if isinstance(module, nn.Linear)
        for p in module.parameters()
    )
    bn_params = sum(
        p.numel()
        for module in decoder.modules()
        if isinstance(module, nn.BatchNorm1d)
        for p in module.parameters()
    )
    total_trainable = sum(p.numel() for p in decoder.parameters() if p.requires_grad)
    return {
        "linear": int(linear_params),
        "batchnorm": int(bn_params),
        "total_trainable": int(total_trainable),
    }


def load_pretrained_decoder(
    name: str = "tahoe",
    model_id: str = DEFAULT_MODEL_ID,
    cache_dir: str | None = "/content/hf_cache",
    local_dir: str | Path | None = None,
    hf_token: str | None = None,
) -> tuple[ExpressionDecoder, dict[str, float]]:
    """Load a CellGemma `ExpressionDecoder` and its `mean_delta_global.json` map.

    Loads from `local_dir` if provided, otherwise downloads `decoders/{name}/*` from
    `google/cellgemma-e4b` on Hugging Face. Always enforces `strict=True`.
    """
    if local_dir is not None:
        base = Path(local_dir)
        cfg_path = base / "config.json"
        weights_path = base / "model.safetensors"
        mean_path = base / "mean_delta_global.json"
    else:
        cfg_path = Path(
            hf_hub_download(
                model_id, f"decoders/{name}/config.json", cache_dir=cache_dir, token=hf_token
            )
        )
        weights_path = Path(
            hf_hub_download(
                model_id,
                f"decoders/{name}/model.safetensors",
                cache_dir=cache_dir,
                token=hf_token,
            )
        )
        mean_path = Path(
            hf_hub_download(
                model_id,
                f"decoders/{name}/mean_delta_global.json",
                cache_dir=cache_dir,
                token=hf_token,
            )
        )

    with cfg_path.open("r", encoding="utf-8") as handle:
        cfg = json.load(handle)

    decoder = ExpressionDecoder(
        input_dim=int(cfg["input_dim"]),
        hidden_dims=list(cfg["hidden_dims"]),
    )
    state_dict = safetensors.torch.load_file(str(weights_path))
    decoder.load_state_dict(state_dict, strict=True)
    decoder.eval()

    mean_deltas: dict[str, float] = {}
    if mean_path.exists():
        with mean_path.open("r", encoding="utf-8") as handle:
            raw_deltas = json.load(handle)
        mean_deltas = {str(k).upper(): float(v) for k, v in raw_deltas.items()}

    return decoder, mean_deltas


def save_decoder(
    decoder: ExpressionDecoder,
    output_dir: str | Path,
    mean_delta_global: Mapping[str, float] | None = None,
) -> Path:
    """Save a trained LUSC `ExpressionDecoder` in exact `google/cellgemma-e4b` safetensors format.

    Clones shared `bn0.*` / `mlp.0.*` tensors so `safetensors.torch.save_file` writes
    all 18 keys compatible with `load_pretrained_decoder(..., strict=True)`.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = {"input_dim": decoder.input_dim, "hidden_dims": list(decoder.hidden_dims)}
    with (out / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(cfg, handle, indent=2)

    tensors = {k: v.detach().clone().cpu() for k, v in decoder.state_dict().items()}
    safetensors.torch.save_file(tensors, str(out / "model.safetensors"))

    if mean_delta_global is not None:
        normalized = {str(k).upper(): float(v) for k, v in mean_delta_global.items()}
        with (out / "mean_delta_global.json").open("w", encoding="utf-8") as handle:
            json.dump(normalized, handle)
    return out


def build_decoder_features(
    up_genes: Sequence[str],
    down_genes: Sequence[str],
    gene_to_idx: Mapping[str, int],
    baseline_expr: np.ndarray,
    eff_up: int | None = None,
    eff_down: int | None = None,
    prior_mode: str = "mean_global",
    task_one_hot: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Construct `(features [N, 12], base_vals [N], gene_indices [N])` for `ExpressionDecoder`."""
    if task_one_hot is None:
        if prior_mode not in TASK_ONE_HOT:
            raise ValueError(f"Unsupported prior_mode {prior_mode!r}.")
        task_oh = list(TASK_ONE_HOT[prior_mode])
    else:
        task_oh = [float(x) for x in task_one_hot]
        if len(task_oh) != 8:
            raise ValueError(f"task_one_hot must have length 8, got {len(task_oh)}.")

    n_up_eff = float(len(up_genes) if eff_up is None else eff_up)
    n_dn_eff = float(len(down_genes) if eff_down is None else eff_down)

    feats: list[list[float]] = []
    base_vals: list[float] = []
    idxs: list[int] = []
    for is_up, g_list in ((1.0, up_genes), (0.0, down_genes)):
        for rank, gene in enumerate(g_list):
            g_upper = gene.upper()
            if g_upper not in gene_to_idx:
                continue
            idx = gene_to_idx[g_upper]
            feats.append([is_up, float(rank), n_up_eff, n_dn_eff] + task_oh)
            base_vals.append(float(baseline_expr[idx]))
            idxs.append(idx)

    if not feats:
        return (
            np.zeros((0, 12), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            [],
        )
    return (
        np.asarray(feats, dtype=np.float32),
        np.asarray(base_vals, dtype=np.float32),
        idxs,
    )


def reconstruct_expression(
    raw_text_or_parsed: Any,
    genes: Sequence[str],
    ctrl_expr: np.ndarray,
    baseline_expr: np.ndarray,
    decoder: ExpressionDecoder,
    prior_mode: str = "mean_global",
    task_one_hot: Sequence[float] | None = None,
    is_truncated: bool = False,
    apply_truncation_clamp: bool = False,
    clamp_floor: int = 550,
    device: str | torch.device = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct `(predicted_expr, predicted_lfc, residual_vec)` from Stage 1 output."""
    from cellgemma_lusc.inference.parser import ParsedResidual, parse_residual_genes

    genes_upper = [g.upper() for g in genes]
    gene_to_idx = {g: i for i, g in enumerate(genes_upper)}
    ctrl = np.asarray(ctrl_expr, dtype=np.float32)
    baseline = np.asarray(baseline_expr, dtype=np.float32)

    if isinstance(raw_text_or_parsed, ParsedResidual):
        parsed = raw_text_or_parsed
    else:
        parsed = parse_residual_genes(
            str(raw_text_or_parsed),
            valid_genes=gene_to_idx.keys(),
            is_truncated=is_truncated,
            apply_truncation_clamp=apply_truncation_clamp,
            clamp_floor=clamp_floor,
        )

    resolved_task_oh = (
        list(_resolve_task_one_hot(prior_mode))
        if task_one_hot is None
        else [float(x) for x in task_one_hot]
    )
    decoder.eval()
    validate_decoder_task_one_hot(decoder, resolved_task_oh)

    residual_vec = np.zeros_like(baseline, dtype=np.float32)
    feats, base_vals, idxs = build_decoder_features(
        up_genes=parsed.up_genes,
        down_genes=parsed.down_genes,
        gene_to_idx=gene_to_idx,
        baseline_expr=baseline,
        eff_up=parsed.eff_up,
        eff_down=parsed.eff_down,
        prior_mode=prior_mode,
        task_one_hot=resolved_task_oh,
    )

    if idxs:
        with torch.no_grad():
            deltas = decoder(
                torch.tensor(feats, dtype=torch.float32, device=device),
                torch.tensor(base_vals, dtype=torch.float32, device=device),
            )
        residual_vec[idxs] = deltas.detach().cpu().numpy().reshape(-1)

    predicted_expr = np.maximum(0.0, baseline + residual_vec).astype(np.float32)
    predicted_lfc = (predicted_expr - ctrl).astype(np.float32)
    return predicted_expr, predicted_lfc, residual_vec


def asymmetric_mse_loss(
    pred_delta: torch.Tensor,
    target_delta: torch.Tensor,
    alpha: float = 50.0,
) -> torch.Tensor:
    """Compute CellGemma Stage 2 asymmetric MSE loss L_recon(alpha) (Eq. M.10).

    Overpredictions (`|pred_delta| > |target_delta|`) are weighted by `alpha`,
    while underpredictions and exact matches carry weight `1.0`.
    """
    pred = pred_delta.view(-1)
    target = target_delta.view(-1)
    weights = torch.where(
        pred.abs() > target.abs(),
        torch.full_like(pred, float(alpha)),
        torch.ones_like(pred),
    )
    return torch.mean(weights * (pred - target) ** 2)


def train_expression_decoder(
    features: np.ndarray | torch.Tensor,
    base_expression: np.ndarray | torch.Tensor,
    target_residuals: np.ndarray | torch.Tensor,
    alpha: float = 50.0,
    val_data: tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor, np.ndarray | torch.Tensor]
    | None = None,
    lr: float = 1e-3,
    batch_size: int = 4096,
    max_epochs: int = 5,
    early_stopping_patience: int = 2,
    seed: int = 42,
    device: str = "cpu",
) -> tuple[ExpressionDecoder, dict[str, list[float]]]:
    """Train an assay-calibrated `ExpressionDecoder` under asymmetric MSE loss L_recon(alpha)."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    feat_t = torch.as_tensor(features, dtype=torch.float32)
    base_t = torch.as_tensor(base_expression, dtype=torch.float32).view(-1)
    targ_t = torch.as_tensor(target_residuals, dtype=torch.float32).view(-1)
    n_samples = int(feat_t.shape[0])
    if n_samples < 2:
        raise ValueError("BatchNorm1d requires at least 2 training samples.")

    decoder = ExpressionDecoder(input_dim=int(feat_t.shape[1]), hidden_dims=DEFAULT_HIDDEN_DIMS).to(
        device
    )
    optimizer = torch.optim.Adam(decoder.parameters(), lr=float(lr))

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0

    for _ in range(int(max_epochs)):
        decoder.train()
        perm = torch.randperm(n_samples)
        epoch_losses: list[float] = []

        for start in range(0, n_samples, int(batch_size)):
            idx = perm[start : start + int(batch_size)]
            if idx.numel() < 2:
                continue  # BatchNorm1d cannot update on a 1-sample trailing batch
            bx = feat_t[idx].to(device)
            bc = base_t[idx].to(device)
            by = targ_t[idx].to(device)

            optimizer.zero_grad(set_to_none=True)
            pred = decoder(bx, bc)
            loss = asymmetric_mse_loss(pred, by, alpha=alpha)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach().cpu().item()))

        mean_train = float(np.mean(epoch_losses)) if epoch_losses else float("nan")
        history["train_loss"].append(mean_train)

        if val_data is not None:
            vx = torch.as_tensor(val_data[0], dtype=torch.float32, device=device)
            vc = torch.as_tensor(val_data[1], dtype=torch.float32, device=device).view(-1)
            vy = torch.as_tensor(val_data[2], dtype=torch.float32, device=device).view(-1)
            decoder.eval()
            with torch.no_grad():
                vpred = decoder(vx, vc)
                vloss = float(asymmetric_mse_loss(vpred, vy, alpha=alpha).cpu().item())
            history["val_loss"].append(vloss)
            if vloss < best_val_loss:
                best_val_loss = vloss
                best_state = {k: v.detach().clone().cpu() for k, v in decoder.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= int(early_stopping_patience):
                    break

    if best_state is not None:
        decoder.load_state_dict(best_state, strict=True)
    decoder.eval()
    return decoder, history
