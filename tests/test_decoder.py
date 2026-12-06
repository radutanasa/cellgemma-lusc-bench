"""Unit tests for exact ExpressionDecoder parameter contract, Eq. M.9/M.10, and safetensors I/O."""

import numpy as np
import pytest
import torch

from cellgemma_lusc.decoder.expression_decoder import (
    EXPECTED_SAFETENSORS_KEYS,
    TASK_ONE_HOT,
    VERIFIED_PRETRAINED_TASK_MODES,
    ExpressionDecoder,
    asymmetric_mse_loss,
    count_parameters,
    load_pretrained_decoder,
    reconstruct_expression,
    save_decoder,
    task_one_hot,
    train_expression_decoder,
    validate_decoder_task_one_hot,
)


def test_expression_decoder_exact_param_count_and_safetensors_keys():
    dec = ExpressionDecoder(input_dim=12, hidden_dims=[32, 32, 32])
    counts = count_parameters(dec)
    assert counts["linear"] == 2593
    assert counts["batchnorm"] == 26
    assert counts["total_trainable"] == 2619
    assert set(dec.state_dict().keys()) == EXPECTED_SAFETENSORS_KEYS
    assert VERIFIED_PRETRAINED_TASK_MODES == {"mean_global"}
    assert TASK_ONE_HOT["mean_global"] == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    # Active trained slots observed in tahoe/k562/l1000 bn0.running_mean[4:12] are indices 0, 1, 2, 7
    for mode, oh in TASK_ONE_HOT.items():
        assert sum(oh) == 1.0 and oh[4] == 0.0 and oh[5] == 0.0 and oh[6] == 0.0, mode


def test_expression_decoder_non_negativity_soft_clamp():
    dec = ExpressionDecoder(input_dim=12, hidden_dims=[32, 32, 32])
    dec.eval()
    # Force extremely large negative pre-clamp output (-500.0)
    with torch.no_grad():
        dec.mlp[-1].weight.zero_()
        dec.mlp[-1].bias.fill_(-500.0)

    feats = torch.zeros((4, 12), dtype=torch.float32)
    ctrl = torch.tensor([0.0, 0.01, 1.5, 10.0], dtype=torch.float32)
    deltas = dec(feats, ctrl).view(-1)
    predicted = ctrl + deltas
    assert torch.all(predicted >= 0.0)
    assert torch.all(torch.isfinite(predicted))


def test_asymmetric_mse_loss_exact_formula():
    # Overprediction: |pred|=3 > |target|=1 -> weight=alpha=50, sq_err=4 -> 200
    # Underprediction: |pred|=0.5 <= |target|=2 -> weight=1, sq_err=2.25 -> 2.25
    pred = torch.tensor([3.0, 0.5])
    target = torch.tensor([1.0, 2.0])
    loss = asymmetric_mse_loss(pred, target, alpha=50.0)
    expected = (50.0 * (3.0 - 1.0) ** 2 + 1.0 * (0.5 - 2.0) ** 2) / 2.0
    assert np.isclose(float(loss.item()), expected, rtol=1e-6)


def test_decoder_save_reload_strict_and_train(tmp_path):
    rng = np.random.default_rng(0)
    n = 128
    feats = rng.normal(size=(n, 12)).astype(np.float32)
    base = rng.uniform(0.0, 5.0, size=(n,)).astype(np.float32)
    target = rng.normal(0.0, 0.2, size=(n,)).astype(np.float32)

    dec, hist = train_expression_decoder(
        features=feats,
        base_expression=base,
        target_residuals=target,
        alpha=5.0,
        val_data=(feats[:32], base[:32], target[:32]),
        batch_size=32,
        max_epochs=2,
        seed=42,
    )
    assert len(hist["train_loss"]) >= 1
    assert len(hist["val_loss"]) >= 1

    out_dir = save_decoder(dec, tmp_path / "lusc_bulk", mean_delta_global={"tp53": 0.12})
    reloaded, mean_deltas = load_pretrained_decoder(local_dir=out_dir)
    assert mean_deltas == {"TP53": 0.12}
    assert set(reloaded.state_dict().keys()) == EXPECTED_SAFETENSORS_KEYS

    genes = ["TP53", "SOX2", "NFE2L2"]
    ctrl = np.array([2.0, 1.0, 0.5], dtype=np.float32)
    baseline = np.array([2.1, 1.0, 0.5], dtype=np.float32)
    pred_expr, pred_lfc, res_vec = reconstruct_expression(
        "+TP53 -SOX2", genes, ctrl, baseline, reloaded, prior_mode="mean_global"
    )
    assert pred_expr.shape == (3,)
    assert np.all(pred_expr >= 0.0)
    assert res_vec[2] == 0.0  # Unpredicted gene gets zero residual
    np.testing.assert_allclose(pred_lfc, pred_expr - ctrl, atol=1e-6)


def test_dead_batchnorm_task_slot_guard_raises_and_allows_trained_slots():
    dec = ExpressionDecoder(input_dim=12, hidden_dims=[32, 32, 32])
    dec.eval()
    # Mirror pretrained decoders/tisch bn0 stats: slots oh[0..3], oh[7] active; oh[4..6] dead (mean=0, var=0)
    with torch.no_grad():
        dec.bn0.running_mean.zero_()
        dec.bn0.running_var.fill_(1.0)
        for slot in (0, 1, 2, 3, 7):
            dec.bn0.running_mean[4 + slot] = 0.2
            dec.bn0.running_var[4 + slot] = 0.16
        for dead_slot in (4, 5, 6):
            dec.bn0.running_mean[4 + dead_slot] = 0.0
            dec.bn0.running_var[4 + dead_slot] = 0.0

    genes = ["TP53", "SOX2", "NFE2L2"]
    ctrl = np.array([2.0, 1.0, 0.5], dtype=np.float32)

    # Dead slots oh[4], oh[5], oh[6] MUST raise ValueError in validator, reconstruct_expression, and forward()
    for dead_slot in (4, 5, 6):
        bad_oh = [0.0] * 8
        bad_oh[dead_slot] = 1.0
        with pytest.raises(ValueError, match="untrained/dead BatchNorm1d"):
            validate_decoder_task_one_hot(dec, bad_oh)
        with pytest.raises(ValueError, match="untrained/dead BatchNorm1d"):
            reconstruct_expression("+TP53 -SOX2", genes, ctrl, ctrl, dec, task_one_hot=bad_oh)
        feats = torch.tensor([[1.0, 0.0, 1.0, 1.0] + bad_oh], dtype=torch.float32)
        with pytest.raises(ValueError, match="untrained/dead BatchNorm1d"):
            dec(feats, torch.tensor([2.0], dtype=torch.float32))

    # Trained slots oh[0] ("unconditioned") and oh[7] ("mean_global") succeed with finite outputs
    for mode in ("unconditioned", "mean_global"):
        oh = task_one_hot(mode)
        validate_decoder_task_one_hot(dec, oh)
        pred_expr, pred_lfc, _ = reconstruct_expression(
            "+TP53 -SOX2", genes, ctrl, ctrl, dec, prior_mode=mode, task_one_hot=oh
        )
        assert np.all(np.isfinite(pred_expr)) and np.all(np.isfinite(pred_lfc))

    # Single-task custom decoder (constant oh[7]==1.0 -> running_mean=1.0, running_var=0.0) stays allowed
    single_task = ExpressionDecoder(input_dim=12, hidden_dims=[32, 32, 32]).eval()
    with torch.no_grad():
        single_task.bn0.running_mean[4:12].zero_()
        single_task.bn0.running_var[4:12].zero_()
        single_task.bn0.running_mean[4 + 7] = 1.0
    validate_decoder_task_one_hot(single_task, task_one_hot("mean_global"))
    with pytest.raises(ValueError, match="untrained/dead BatchNorm1d"):
        validate_decoder_task_one_hot(single_task, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0])

