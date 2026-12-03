"""Stage 1 signed residual DEG (`+GENE`/`-GENE`) parser and truncation handler."""

from __future__ import annotations

from dataclasses import dataclass
from typing import AbstractSet, Iterable

DEFAULT_SPACE_CLAMP_FLOOR = 550


@dataclass(frozen=True)
class ParsedResidual:
    """Parsed Stage 1 signed residual DEG list preserving first-occurrence ranks."""

    up_genes: list[str]
    down_genes: list[str]
    interleaved: list[tuple[str, str, int]]  # (signed_token, symbol, 0-based direction rank)
    raw_signed_token_count: int
    dropped_unknown_count: int
    duplicate_count: int
    is_truncated: bool
    apply_truncation_clamp: bool
    eff_up: int
    eff_down: int

    @property
    def n_up(self) -> int:
        return len(self.up_genes)

    @property
    def n_down(self) -> int:
        return len(self.down_genes)

    @property
    def total_genes(self) -> int:
        return len(self.up_genes) + len(self.down_genes)


def detect_truncation(
    generated_token_count: int,
    max_new_tokens: int,
    finish_reason: str | None = None,
) -> bool:
    """Detect whether Stage 1 generation terminated due to hitting `max_new_tokens`."""
    if finish_reason is not None:
        reason = finish_reason.strip().lower()
        if reason == "length":
            return True
        if reason in ("stop", "eos", "end_of_turn"):
            return False
    return int(generated_token_count) >= int(max_new_tokens)


def parse_residual_genes(
    raw_text: str,
    valid_genes: AbstractSet[str] | Iterable[str] | None = None,
    is_truncated: bool = False,
    apply_truncation_clamp: bool = False,
    clamp_floor: int = DEFAULT_SPACE_CLAMP_FLOOR,
) -> ParsedResidual:
    """Parse `+GENE` / `-GENE` residual tokens with first-occurrence deduplication.

    Matches the exact semantics of `spaces/google/cellgemma/engine.py` (lines 740-763):
    - Only tokens prefixed with `+` or `-` (length >= 2) are considered.
    - Symbols are normalized to uppercase HGNC.
    - First occurrence across both directions wins; duplicates are skipped.
    - When `valid_genes` is provided, symbols outside that vocabulary are discarded.
    - If `is_truncated=True` and `apply_truncation_clamp=True`, effective list counts
      for Stage 2 `ExpressionDecoder` inputs are clamped via `max(len, clamp_floor)`
      (reproducing the Space heuristic for Tier 4 truncation ablations).
    """
    valid_set: set[str] | None = (
        None if valid_genes is None else {str(g).upper() for g in valid_genes}
    )

    up_genes: list[str] = []
    down_genes: list[str] = []
    interleaved: list[tuple[str, str, int]] = []
    seen: set[str] = set()
    raw_signed = 0
    dropped_unknown = 0
    duplicates = 0

    for tok in raw_text.split():
        if len(tok) < 2 or tok[0] not in ("+", "-"):
            continue
        raw_signed += 1
        sign = tok[0]
        sym = tok[1:].upper()
        if valid_set is not None and sym not in valid_set:
            dropped_unknown += 1
            continue
        if sym in seen:
            duplicates += 1
            continue
        seen.add(sym)
        if sign == "+":
            dir_rank = len(up_genes)
            up_genes.append(sym)
            interleaved.append(("+" + sym, sym, dir_rank))
        else:
            dir_rank = len(down_genes)
            down_genes.append(sym)
            interleaved.append(("-" + sym, sym, dir_rank))

    if is_truncated and apply_truncation_clamp:
        eff_up = max(len(up_genes), int(clamp_floor))
        eff_down = max(len(down_genes), int(clamp_floor))
    else:
        eff_up = len(up_genes)
        eff_down = len(down_genes)

    return ParsedResidual(
        up_genes=up_genes,
        down_genes=down_genes,
        interleaved=interleaved,
        raw_signed_token_count=raw_signed,
        dropped_unknown_count=dropped_unknown,
        duplicate_count=duplicates,
        is_truncated=is_truncated,
        apply_truncation_clamp=apply_truncation_clamp,
        eff_up=eff_up,
        eff_down=eff_down,
    )
