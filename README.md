# KillKV

**WHT-Rotated 2-Bit Paged Key-Sketch + Weighted Importance Scoring for Sparse KV-Cache Retrieval (PyTorch Prototype + Mojo CUDA Kernel)**

KillKV is an experimental, training-free KV-Cache compression prototype exploring how an orthogonal **Walsh–Hadamard Transform (`WHT-128`)** applied to a **2-bit bit-packed Key-Sketch (`6.25%` of FP16 KV size)** improves paged sparse retrieval over standard `min/max` page bounds and static eviction heuristics.

### Execution Models (VRAM Capacity vs. Memory Bandwidth)
To avoid ambiguity between GPU memory capacity and decode memory bandwidth, KillKV targets three distinct regimes:
1. **GPU-Resident Sparse Attention (Bandwidth Mode)**: Full FP16 K/V tensors remain in GPU VRAM; the 2-bit WHT Key-Sketch selects the top `10%–15%` pages per step. **Saves decode HBM bandwidth, not GPU VRAM capacity.**
2. **CPU-Offloaded Paged KV (VRAM Capacity Mode)**: Inactive FP16 K/V pages live in host CPU RAM while only the `10%` active FP16 pages + `6.25%` 2-bit WHT Key-Sketch reside in GPU VRAM (**`16.25%` GPU VRAM = `6.15×` GPU KV capacity reduction**, or `21.6%` = `4.62×` at `15%` active budget). **Trade-off**: PCIe page transfers dominate decode latency unless amortized across steps (e.g., periodic stride reuse).
3. **Static Eviction Mode (`R2` only)**: Permanently drops `90%` of tokens after prefill using only the 5-parameter importance score (`10×` true VRAM cut, no retrieval index; evaluated in Table 3).

---

## Architecture

![KillKV: End-to-End Query-Aware KV-Cache Compression Pipeline](assets/01_end_to_end_pipeline.jpg)

```mermaid
flowchart LR
    A["Prefill Keys & Values (L tokens)"] --> B["WHT-128 Orthogonal Rotation"]
    B --> C["2-Bit UInt32 Bit-Packed Key-Sketch (6.25% of FP16 KV)"]
    A --> D["5-Param Importance Score R2 (attn_sum * v_norm, age-decayed attn_win4, k_norm)"]
    Q["User Query (RoPE aligned)"] --> E["Sink-Masked 2-Bit Query Relevance (+ optional 2-Hop Expansion)"]
    C --> E
    D --> F["Cross-Layer Page Consensus (P=8) + Causal +1/+2 Page Boost"]
    E --> F
    F --> G["Top-B Active FP16 Pages (10%-15% active KV)"]
    G --> H["Decode"]
```

### Core Components

1. **WHT-128 Rotated 2-Bit Key-Sketch**: applies an orthogonal Walsh–Hadamard Transform before symmetric 2-bit quantization (`16` keys packed per `UInt32`), spreading key outliers so 2-bit dot products stay accurate at **half the metadata footprint** of FP16 `min/max` page bounds (`6.25%` vs `12.5%` at `P=8`).

   ![KillKV — WHT-128 Rotated 2-Bit Key-Sketch & Bit-Packing](assets/02_wht_2bit_key_sketch.jpg)

2. **5-Parameter Importance Score (`R2`)**: a compact weighted combination of standard attention signals selected via evolutionary search + GPU Nelder/Cross-Entropy tuning on a 174-token calibration passage (`Qwen2.5-0.5B`) and transferred untouched to `3B` and `7B`:
   ```python
   score = p0 * attn_sum * (1.0 + p1 * v_norm) + p2 * (attn_win4 / (1.0 + p3 * age_norm)) + p4 * k_norm
   ```

   ![KillKV — Symbolically Discovered 5-Parameter Scoring (R2)](assets/03_r2_scoring_formula.jpg)

3. **Cross-Layer Page Consensus + Causal `+1/+2` Page Boost (`P=8`)**: aggregates 2-bit query relevance across layers (with sink-masked softmax) and boosts the `+1/+2` pages immediately following a high-scoring entity page so multi-token factual spans are not split across page boundaries.

   ![KillKV — Cross-Layer Page Consensus & Causal +1/+2 Page Boost](assets/04_consensus_causal_boost.jpg)

4. **Mojo 1.3 CUDA Bit-Packed Kernel**: standalone GPU microbenchmark implementing true `UInt32` 2-bit packing and fused paged scoring (`kernels/killkv_2bit_paged.mojo`).

---

## Prototype Benchmarks (Real Pretrained Weights)

> **Important Harness Disclosure**: In Tables 1 and 2, all methods are evaluated inside the **same one-shot, pre-decode harness** (compressing/selecting pages once before greedy answer generation, without leaking the question into prefill).
> - `SnapKV` is evaluated **query-agnostically** (before seeing the question), not in its original prompt-aware prefill setting.
> - `Quest` is evaluated **one-shot** with uncontextualized question queries, not in its official per-step, per-layer decode loop.
> Consequently, these numbers measure relative behavior **under this specific one-shot harness** and should not be read as beating the official per-step Quest or prompt-aware SnapKV repositories.

### 1. 2K-Context 10-Needle Prototype Eval (`Qwen/Qwen2.5-3B-Instruct`, 36 layers, `D=128`, `L=2,000`, `n=10`)

The key ablation is **KillKV V1 (no WHT) vs. KillKV V2 (with WHT-128)** at the exact same `16.25%` GPU footprint (`10%` active FP16 KV + `6.25%` 2-bit K-Sketch):

| Method (`Qwen2.5-3B-Instruct`, `L = 2,000`, one-shot harness) | Active KV + Meta | Recall (`5%..95%`) | `Q1..Q10` Map |
| --- | :---: | :---: | --- |
| **Full Cache (FP16 Oracle)** | `100%` | `10/10` (`100%`) | `OK OK OK OK OK OK OK OK OK OK` |
| **StreamingLLM** (`4 sink + LRU`) | `20.0%` | `2/10` (`20%`) | `-- -- -- -- -- -- -- -- OK OK` |
| **H2O** (`attn_sum`) | `20.0%` | `0/10` (`0%`) | `-- -- -- -- -- -- -- -- -- --` |
| **SnapKV-Full** (`win16 + 1D pool`, query-agnostic) | `20.0%` | `0/10` (`0%`) | `-- -- -- -- -- -- -- -- -- --` |
| **Quest** (`min/max P=8`, one-shot harness) | `22.5%` (`10% + 12.5%`) | `1/10` (`10%`) | `-- -- -- -- -- -- -- -- -- OK` |
| **KillKV V1** (`10%` KV + `6.25%` 2-bit K, **no WHT**) | `16.25%` | `6/10` (`60%`) | `OK OK -- OK -- -- OK -- OK OK` |
| **KillKV V2** (`10%` KV + `6.25%` **WHT-128 2-bit K**) | **`16.25%`** | **`10/10` (`100%`)** | **`OK OK OK OK OK OK OK OK OK OK`** |
| **KillKV V2 Ultra** (`15%` `4bK/2bV` + Tail Centroids) | `~11.0%` | `8/10` (`80%`) | `-- -- OK OK OK OK OK OK OK OK` |

*(On 4-bit `Qwen2.5-7B-Instruct` in `benchmarks/bench_7b_official.py` at `L=2,000`, raw completion without chat template caused even Full Cache to score `5/10`; KillKV V2 scored `6/10` vs `0–1/10` for the one-shot baselines, which on `n=10` is within statistical noise relative to Full Cache and requires a larger `8K–32K` chat-templated eval to be conclusive.)*

### 2. Multi-Hop Variable Tracking + Multi-Turn (`Qwen2.5-3B-Instruct`, `L=799`, `16.25%` footprint)

| Method (`benchmarks/bench_v02_multihop.py`) | Active KV + Meta | Multi-Hop VT (`2-hop`/`3-hop`) | Multi-Turn Facts | **Total** |
| --- | :---: | :---: | :---: | :---: |
| **Full Cache (Oracle)** | `100%` | `2/3` | `3/3` | `5/6` (`83%`) |
| **KillKV v0.1 (`1-hop`)** | `16.25%` | `1/3` | `3/3` | `4/6` (`66%`) |
| **KillKV v0.1 (`2-hop K-Sketch Expansion`)** | `16.25%` | `2/3` *(solves 3-hop `CODE_Z`)* | `2/3` | `4/6` (`66%`) |

### 3. Pure Static Eviction Perplexity (`Qwen2.5-0.5B-Instruct`, `L=707 → B=71`, `10%` VRAM, no retrieval)

| Method (`10%` VRAM, unseen OOD continuation) | Perplexity (PPL) | KL-Div vs 100% | Top-1 Agree |
| --- | :---: | :---: | :---: |
| **Full Cache (100% Oracle)** | `23.642` | `0.0000` | `100.0%` |
| **LRU** / **SnapKV-win4** / **StreamingLLM** | `1471.7` / `120.7` / `75.3` | `4.19` / `1.24` / `0.89` | `28.3%` / `56.7%` / `70.0%` |
| **H2O (`attn_sum`)** | `40.884` | `0.4387` | `68.3%` |
| **KillKV `R2` (5-param static)** | **`36.724`** | **`0.3689`** | **`70.0%`** |

### 4. Standalone Mojo 1.3 CUDA Kernel Microbenchmark (`kernels/killkv_2bit_paged.mojo`, RTX 5070 Ti)

![KillKV — Native Mojo 1.3 CUDA Kernel & Verified Benchmarks](assets/05_mojo_kernel_benchmarks.jpg)

Llama-3-8B / Qwen2.5-7B geometry (`32` layers × `8` KV-heads × `D = 128`, `15%` active FP16 KV + `6.6%` bit-packed 2-bit K-Sketch = **`21.6%` total = `4.62×`**, or `16.6%` = **`6.0×`** at `10%` active KV):

| Context `L` | 2-Bit Pack (`1` / `32` layers, prefill) | Scoring + Boost Kernel Only (`1` / `32` layers) | Full FP16 → `15%`+2b VRAM |
| :---: | :---: | :---: | :---: |
| **`16,384`** | `0.276 ms` / `8.83 ms` | `0.100 ms` / `3.21 ms` | `2,048 MB` → `443.2 MB` (`4.62×`) |
| **`32,768`** | `0.637 ms` / `20.38 ms` | `0.108 ms` / `3.46 ms` | `4,096 MB` → `886.4 MB` (`4.62×`) |

> **Latency Caveat**: The `108 µs/layer` (`3.46 ms` across 32 layers) figure measures **the fused 2-bit scoring + causal boost kernel only**—it does **not** include WHT rotation of `Q`, top-k selection, PCIe offload/gather (if CPU-offloaded), or FlashAttention. In our PyTorch end-to-end decode audit on `Qwen2.5-3B` (`batch=1, L=2,000`, `benchmarks/bench_speed_vram.py`), throughput moved from **`21.5 tok/s` to `22.6 tok/s` (`1.05×`)** because at `L=2,000, batch=1` decode is bound by reading the `6 GB` model weights rather than the `70 MB` KV-Cache.

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. WHT ablation & 10-needle eval on Qwen2.5-3B-Instruct (L=2,000)
python benchmarks/bench_10needle_3b.py

# 2. 1-hop vs 2-hop K-Sketch expansion on Multi-Hop VT
python benchmarks/bench_v02_multihop.py

# 3. Standalone Mojo 1.3 CUDA 2-bit bit-packed kernel microbenchmark (16K & 32K)
mojo kernels/killkv_2bit_paged.mojo
```

---

## Known Limitations & Roadmap

- **Scale of accuracy evals**: Current accuracy evals are prototype-scale (`L=799–2,000`, `n=6–10`). Next milestone: full **RULER (`8K–32K`)** and **LongBench** evaluation against official `Quest`, `SnapKV`, and `KVPress` implementations.
- **End-to-end fused decode**: Integrate WHT rotation + top-k + gather + FlashAttention into a single end-to-end CUDA/Mojo decode benchmark at `L=16K–32K` (`batch=1..16`) with periodic stride reuse (`s=2`).
- **Consumer engine integration**: `llama.cpp` C++/CUDA patch for local `.gguf` models and `vLLM` PagedAttention backend.

## License

MIT License — see [LICENSE](LICENSE).
