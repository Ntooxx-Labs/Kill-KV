"""KillKV v0.2 Multi-Hop Benchmark: v0.1 (1-hop) vs v0.2 (3-hop Iterative K-Sketch Expansion) on Qwen2.5-3B."""

import os
import sys
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from killkv import KillKVConfig, build_hadamard, select_killkv_pages
from benchmarks.bench_7b_official import RULER_SEGMENTS, RULER_TASKS, extract_all, query_scores, build_evicted, greedy_ans, clone_full

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"


def main():
    t0 = time.time()
    device = "cuda"
    print(f"=== KillKV v0.2 MULTI-HOP BENCHMARK ({MODEL_ID}, 16.0% VRAM) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, local_files_only=True, dtype=torch.float16, attn_implementation="eager"
    ).to(device).eval()

    doc = "\n\n".join(RULER_SEGMENTS)
    ids = tok(doc, return_tensors="pt")["input_ids"].to(device)
    L = ids.shape[1]
    H = build_hadamard(128, device)
    pkv_full, feats = extract_all(model, ids, H, device)
    q_data = [query_scores(model, tok, q, feats, L, device) for q, _ in RULER_TASKS]

    configs = [
        ("Full Cache (100% Oracle)", None),
        ("KillKV v0.1 (1-hop, 16.0% VRAM)", KillKVConfig(active_kv_frac=0.10, multihop_iters=1)),
        ("KillKV v0.2 (2-hop K-Sketch, 16.0% VRAM)", KillKVConfig(active_kv_frac=0.10, multihop_iters=2)),
        ("KillKV v0.2 (3-hop K-Sketch, 16.0% VRAM)", KillKVConfig(active_kv_frac=0.10, multihop_iters=3)),
    ]

    for name, cfg in configs:
        vt_ok, mt_ok, flags = 0, 0, []
        for qi, (q_txt, exps) in enumerate(RULER_TASKS):
            if cfg is None:
                cache = clone_full(pkv_full)
            else:
                top_p_list = select_killkv_pages(feats, q_data[qi][0], L, cfg)
                tk = []
                for tp in top_p_list:
                    H_kv = tp.shape[0]
                    idx = (tp.unsqueeze(-1) * 8 + torch.arange(8, device=device).view(1, 1, 8)).view(H_kv, -1).clamp(max=L - 1)
                    idx, _ = torch.sort(idx, dim=-1)
                    tk.append(idx)
                cache = build_evicted(pkv_full, tk)
            ans = greedy_ans(model, tok, cache, q_txt, L, device)
            ok = any(e in ans.lower() for e in exps)
            if qi < 3: vt_ok += int(ok)
            else: mt_ok += int(ok)
            flags.append("OK" if ok else "--")
        tot = vt_ok + mt_ok
        print(f"  {name:44s} | VT:{vt_ok}/3 | MT:{mt_ok}/3 | TOT:{tot}/6 ({tot*100//6:3d}%) | {' '.join(flags)}", flush=True)

    print(f"\nCompletato in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
