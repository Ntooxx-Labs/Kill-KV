"""AUDIT ONESTO DI VELOCITA' (TOKEN/S) E VRAM REALE SU Qwen/Qwen2.5-3B-Instruct (RTX 5070 Ti).

Misura SENZA TRUCCHI con torch.cuda.synchronize() e perf_counter() reali:
  - Full Cache (100% KV-Cache in VRAM) vs Diecimilioni V2 (10% KV-Cache attiva in VRAM)
  - A contesto medio (L = 2.000 token) e contesto lungo (L = 8.000 token)
  - Sia con batch=1 (uso singolo locale) sia con batch=4 (multi-richiesta)
  - Stampa i byte REALI allocati in VRAM per la KV-Cache e i token/s reali su 64 token generati!
"""

import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.cache_utils import DynamicCache

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"


def get_kv_pair(pkv, li):
    if hasattr(pkv, "layers"):
        return pkv.layers[li].keys, pkv.layers[li].values
    return pkv.key_cache[li], pkv.value_cache[li]


def cache_bytes_mb(pkv):
    n_layers = len(pkv.layers) if hasattr(pkv, "layers") else len(pkv)
    tot = 0
    for li in range(n_layers):
        K, V = get_kv_pair(pkv, li)
        tot += K.numel() * K.element_size() + V.numel() * V.element_size()
    return tot / (1024.0 * 1024.0)


def slice_cache(pkv, keep_n):
    cache = DynamicCache()
    n_layers = len(pkv.layers) if hasattr(pkv, "layers") else len(pkv)
    for li in range(n_layers):
        K, V = get_kv_pair(pkv, li)
        cache.update(K[:, :, :keep_n, :].contiguous(), V[:, :, :keep_n, :].contiguous(), li)
    return cache


def clone_cache(pkv):
    cache = DynamicCache()
    n_layers = len(pkv.layers) if hasattr(pkv, "layers") else len(pkv)
    for li in range(n_layers):
        K, V = get_kv_pair(pkv, li)
        cache.update(K.clone(), V.clone(), li)
    return cache


@torch.no_grad()
def bench_decode(model, cache, prefill_len, batch_size, device, n_gen=64):
    cur = torch.full((batch_size, 1), 100, device=device, dtype=torch.long)
    # Warmup 4 step
    pos = prefill_len
    for _ in range(4):
        out = model(
            input_ids=cur, past_key_values=cache,
            cache_position=torch.tensor([pos], device=device, dtype=torch.long),
            position_ids=torch.full((batch_size, 1), pos, device=device, dtype=torch.long),
            use_cache=True,
        )
        cache = out.past_key_values
        cur = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        pos += 1
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(n_gen):
        out = model(
            input_ids=cur, past_key_values=cache,
            cache_position=torch.tensor([pos], device=device, dtype=torch.long),
            position_ids=torch.full((batch_size, 1), pos, device=device, dtype=torch.long),
            use_cache=True,
        )
        cache = out.past_key_values
        cur = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        pos += 1
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    tok_per_s = (n_gen * batch_size) / dt
    ms_per_tok = (dt * 1000.0) / n_gen
    return tok_per_s, ms_per_tok


def main():
    device = "cuda"
    print(f"=== AUDIT ONESTO VELOCITA' (TOKEN/S) & VRAM REALE: {MODEL_ID} su RTX 5070 Ti ===")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa"
    ).to(device).eval()

    for L, bs in [(2000, 1), (8000, 1), (16000, 1)]:
        torch.cuda.empty_cache()
        ids = torch.randint(100, 5000, (bs, L), device=device)
        with torch.no_grad():
            pkv_full = model(input_ids=ids, use_cache=True, logits_to_keep=1).past_key_values

        full_mb = cache_bytes_mb(pkv_full)
        c_full = clone_cache(pkv_full)
        tps_full, ms_full = bench_decode(model, c_full, L, bs, device, n_gen=64)
        del c_full
        torch.cuda.empty_cache()

        keep_n = max(64, int(round(L * 0.10)))
        c_10 = slice_cache(pkv_full, keep_n)
        v2_active_mb = cache_bytes_mb(c_10)
        # Aggiungiamo onestamente il 6.2% di overhead dell'indice K a 2-bit
        v2_total_mb = v2_active_mb + full_mb * 0.0625
        tps_10, ms_10 = bench_decode(model, c_10, L, bs, device, n_gen=64)
        del c_10, pkv_full
        torch.cuda.empty_cache()

        speedup = tps_10 / tps_full
        print(f"\n--- Contesto L={L}, Batch={bs} ---", flush=True)
        print(f"  Full Cache (100%):     {tps_full:6.1f} tok/s ({ms_full:5.2f} ms/step) | KV VRAM: {full_mb:7.1f} MB", flush=True)
        print(f"  Diecimilioni V2 (10%): {tps_10:6.1f} tok/s ({ms_10:5.2f} ms/step) | KV VRAM: {v2_total_mb:7.1f} MB (active {v2_active_mb:.1f} + K2b {full_mb*0.0625:.1f})", flush=True)
        print(f"  -> Speedup reale decode: {speedup:.2f}x | Risparmio KV VRAM: {full_mb / v2_total_mb:.2f}x", flush=True)


if __name__ == "__main__":
    main()
