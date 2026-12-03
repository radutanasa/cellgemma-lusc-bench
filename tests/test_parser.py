"""Unit tests for Stage 1 signed residual DEG parser and truncation clamping."""

from cellgemma_lusc.inference.parser import detect_truncation, parse_residual_genes


def test_parse_residual_genes_dedup_and_vocab_filter():
    raw = "+sox2 -tp53 +SOX2 -SOX2 +UNKNOWN_GENE +nfe2l2 -mdm2 + junk -"
    parsed = parse_residual_genes(
        raw,
        valid_genes={"SOX2", "TP53", "NFE2L2", "MDM2"},
        is_truncated=False,
        apply_truncation_clamp=False,
    )
    assert parsed.up_genes == ["SOX2", "NFE2L2"]
    assert parsed.down_genes == ["TP53", "MDM2"]
    assert parsed.interleaved == [
        ("+SOX2", "SOX2", 0),
        ("-TP53", "TP53", 0),
        ("+NFE2L2", "NFE2L2", 1),
        ("-MDM2", "MDM2", 1),
    ]
    assert parsed.dropped_unknown_count == 1
    assert parsed.duplicate_count == 2
    assert parsed.eff_up == 2
    assert parsed.eff_down == 2


def test_parse_residual_genes_truncation_clamp_550():
    raw = "+SOX2 -TP53 +NFE2L2"
    unclamped = parse_residual_genes(raw, is_truncated=True, apply_truncation_clamp=False)
    assert unclamped.eff_up == 2
    assert unclamped.eff_down == 1

    clamped = parse_residual_genes(
        raw, is_truncated=True, apply_truncation_clamp=True, clamp_floor=550
    )
    assert clamped.eff_up == 550
    assert clamped.eff_down == 550

    not_truncated = parse_residual_genes(
        raw, is_truncated=False, apply_truncation_clamp=True, clamp_floor=550
    )
    assert not_truncated.eff_up == 2
    assert not_truncated.eff_down == 1


def test_detect_truncation():
    assert detect_truncation(512, 512) is True
    assert detect_truncation(400, 512) is False
    assert detect_truncation(200, 8192, finish_reason="length") is True
    assert detect_truncation(8192, 8192, finish_reason="stop") is False
