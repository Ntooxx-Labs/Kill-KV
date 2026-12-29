"""KillKV: 6.25x KV-Cache Compression via WHT-Rotated 2-Bit Paged Key-Sketch + Symbolic R2 Scoring."""

from .cache import KillKVConfig, build_hadamard, wht_quant_dequant, killkv_r2_score, select_killkv_pages

__all__ = [
    "KillKVConfig",
    "build_hadamard",
    "wht_quant_dequant",
    "killkv_r2_score",
    "select_killkv_pages",
]
