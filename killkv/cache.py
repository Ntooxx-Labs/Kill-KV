"""KillKV core module: WHT-128 2-Bit Paged Key-Sketch + Symbolically Discovered R2 Scoring."""

from dataclasses import dataclass
import torch
import torch.nn.functional as F


@dataclass
class KillKVConfig:
    page_size: int = 8
    active_kv_frac: float = 0.10
    key_sketch_bits: int = 2
    r2_weight: float = 0.25
    rel_weight: float = 2.50
    global_consensus: float = 0.70
    causal_boost_1: float = 0.75
    causal_boost_2: float = 0.60
    # v0.2: Multi-hop iterative K-Sketch expansion + decode stride reuse (StrideKV-style)
    multihop_iters: int = 2
    hop_decay: float = 0.55
    decode_stride: int = 2
    # 5 parameters discovered by Symbolic FunSearch + GPU Compass (Gemma R2)
    r2_params: tuple = (0.0684, 1.3216, 4.8731, 1.6276, -0.0104)


def build_hadamard(dim: int, device: torch.device) -> torch.Tensor:
    """Normalized orthogonal Walsh-Hadamard matrix H (H @ H.T == I) for outlier decorrelation."""
    H = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while H.shape[0] < dim:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / (dim ** 0.5)


def wht_quant_dequant(x: torch.Tensor, H: torch.Tensor, bits: int = 2) -> torch.Tensor:
    """Rotate via WHT -> symmetric N-bit quantization -> inverse WHT."""
    xr = torch.matmul(x.float(), H)
    levels = (1 << bits) - 1
    half = levels / 2.0
    scale = xr.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / half
    q = torch.clamp(torch.round(xr / scale + half), 0.0, float(levels))
    return torch.matmul((q - half) * scale, H.t()).to(x.dtype)


def killkv_r2_score(
    attn_sum: torch.Tensor,
    attn_win4: torch.Tensor,
    v_norm: torch.Tensor,
    k_norm: torch.Tensor,
    age_norm: torch.Tensor,
    params: tuple = (0.0684, 1.3216, 4.8731, 1.6276, -0.0104),
) -> torch.Tensor:
    """Symbolically discovered 5-parameter importance score (Gemma R2):
    V-norm modulated H2O + hyperbolically age-decayed SnapKV window + key-norm anchor.
    """
    p0, p1, p2, p3, p4 = params
    return (
        p0 * attn_sum * (1.0 + p1 * v_norm)
        + p2 * (attn_win4 / (1.0 + p3 * age_norm))
        + p4 * k_norm
    )


def expand_multihop_relevance(
    feats_per_layer: list,
    query_rels_per_layer: list,
    cfg: KillKVConfig = KillKVConfig(),
) -> list:
    """KillKV v0.2: Iterative Multi-Hop K-Sketch Expansion (zero extra VRAM).
    Uses the top retrieved tokens' WHT 2-bit keys to query the 2-bit K-Sketch again,
    chasing multi-hop variable chains (e.g. CODE_Z -> CODE_Y -> CODE_X = 9041).
    """
    if cfg.multihop_iters <= 1:
        return query_rels_per_layer

    expanded = [r.clone() for r in query_rels_per_layer]
    for hop in range(1, cfg.multihop_iters):
        weight = cfg.hop_decay ** hop
        # Use cross-layer consensus of current relevance to pick the top-16 anchor tokens
        g_rel = torch.stack(expanded, dim=0).mean(dim=0)  # [H_kv, L]
        top_anchors = torch.topk(g_rel, k=min(16, g_rel.shape[-1]), dim=-1).indices  # [H_kv, K_a]
        for li, d in enumerate(feats_per_layer):
            K2 = d["K_2bit"]  # [H_kv, L, D]
            H_kv, L, D = K2.shape
            Kn = F.normalize(K2, dim=-1)
            anc_idx = top_anchors.unsqueeze(-1).expand(-1, -1, D)
            K_anc = torch.gather(Kn, 1, anc_idx)  # [H_kv, K_a, D]
            # Cosine similarity between anchor keys and all past keys in 2-bit sketch
            sim = torch.bmm(K_anc, Kn.transpose(1, 2))  # [H_kv, K_a, L]
            sim[..., :4] = -1.0  # mask sinks
            hop_rel = F.softmax(sim * 8.0, dim=-1).max(dim=1).values  # [H_kv, L]
            hop_rel = hop_rel + 0.6 * F.avg_pool1d(hop_rel.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)
            expanded[li] = expanded[li] + weight * hop_rel
    return expanded


def select_killkv_pages(
    feats_per_layer: list,
    query_rels_per_layer: list,
    seq_len: int,
    cfg: KillKVConfig = KillKVConfig(),
) -> list:
    """Select top-B pages per (layer, kv_head) using KillKV v0.2:
    Gemma R2 + Multi-Hop WHT 2-bit Query Relevance + Cross-Layer Consensus + Causal (+1/+2) Page Boost.
    """
    rels = expand_multihop_relevance(feats_per_layer, query_rels_per_layer, cfg)
    n_pages = (seq_len + cfg.page_size - 1) // cfg.page_size
    b_pages = max(4, int(round(seq_len * cfg.active_kv_frac)) // cfg.page_size)
    global_rel = torch.stack(rels, dim=0).mean(dim=0)

    selected = []
    for li, d in enumerate(feats_per_layer):
        r2 = killkv_r2_score(
            d["attn_sum"], d["attn_win4"], d["v_norm"], d["k_norm"], d["age_norm"], cfg.r2_params
        )
        rel = (1.0 - cfg.global_consensus) * rels[li] + cfg.global_consensus * global_rel
        r2_n = (r2 - r2.mean(dim=-1, keepdim=True)) / (r2.std(dim=-1, keepdim=True) + 1e-6)
        rel_n = (rel - rel.mean(dim=-1, keepdim=True)) / (rel.std(dim=-1, keepdim=True) + 1e-6)

        sc = cfg.r2_weight * r2_n + cfg.rel_weight * rel_n
        h_kv = sc.shape[0]
        sc_pad = F.pad(sc, (0, n_pages * cfg.page_size - seq_len), value=-1e4).view(h_kv, n_pages, cfg.page_size)
        base_p = sc_pad.max(dim=-1).values + 0.3 * sc_pad.mean(dim=-1)
        page_sc = base_p.clone()
        page_sc[:, 1:] += cfg.causal_boost_1 * base_p[:, :-1]
        page_sc[:, 2:] += cfg.causal_boost_2 * base_p[:, :-2]
        page_sc[:, 0] = 1e6  # always protect page 0 (attention sinks)
        selected.append(torch.topk(page_sc, k=b_pages, dim=-1).indices)
    return selected
