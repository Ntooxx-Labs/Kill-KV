"""KillKV Official 7B/8B Benchmark (Qwen/Qwen2.5-7B-Instruct, 4-bit NF4 on 16GB GPU).

Runs BOTH verified long-context suites in a single model load:
  Suite A: 10-Needle Retrieval across 10 depths (5%..95%) at L=2,000 tokens
  Suite B: RULER-style Multi-Hop Variable Tracking (2-hop & 3-hop) + Multi-Turn Facts

Head-to-head comparison:
  - Full Cache (100% VRAM - Oracle)
  - StreamingLLM (20% VRAM)
  - H2O (20% VRAM)
  - SnapKV-Full (win16 + 1D pool, query-agnostic, 20% VRAM)
  - Quest ICML'24 (min/max P=8, 10% KV + 12.5% meta = 22.5% VRAM)
  - KillKV V2 (10% KV FP16 + 6% WHT-128 2-bit K-Sketch = 16.0% VRAM)
"""

import argparse
import os
import sys
import time
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from transformers.cache_utils import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from killkv import KillKVConfig, build_hadamard, wht_quant_dequant, select_killkv_pages

FILLERS = [
    "Oceanographic surveys mapped deep hydrothermal vents, abyssal plains, and shifting thermal currents that govern global climate exchange between polar ice shelves and equatorial basins. Autonomous underwater vehicles traverse thousands of kilometers using acoustic modems, inertial measurement units, and low-power embedded processors that operate for months without surface recovery.",
    "Atmospheric physicists studying stratospheric gravity waves observed multiscale interactions where fast acoustic oscillations couple weakly to slow zonal wind drifts. Numerical weather models discretize these coupled partial differential equations on icosahedral grids spanning millions of cells, trading spatial resolution against ensemble size to quantify forecast uncertainty.",
    "Computational neuroscientists modeling cortical microcircuits demonstrated that balanced excitation and inhibition allow biological neural networks to maintain persistent working memory without runaway saturation. Local synaptic plasticity rules rely strictly on pre-synaptic and post-synaptic activity traces rather than global backpropagation across distant regions.",
    "In modern silicon photonics, waveguides etched into silicon-on-insulator wafers route optical pulses with sub-picosecond dispersion, enabling low-energy matrix multiplications directly in the analog domain. Thermal crosstalk between adjacent micro-ring resonators remains an engineering hurdle requiring closed-loop feedback controllers executing in microseconds.",
    "Archival librarians digitizing nineteenth-century astronomical glass plates developed automated dust-removal pipelines that separate genuine faint variable stars from emulsion scratches. By comparing multi-epoch exposures across fifty years, astronomers uncovered previously unnoticed orbital perturbations in outer solar system bodies.",
    "Structural engineers monitoring suspension bridges deployed dense arrays of fiber-optic strain gauges capable of sampling structural resonance at one kilohertz. Edge microcontrollers filter out routine traffic vibrations and transmit only anomalous modal shifts triggered by severe wind gusts or cable fatigue.",
    "Deep-sea biologists sampling the Mariana Trench identified piezophilic bacteria whose cell membranes incorporate unsaturated fatty acids to preserve fluidity under pressures exceeding one thousand atmospheres. Genomic sequencing confirmed specialized chaperone proteins that prevent enzymatic misfolding in extreme cold.",
    "Distributed storage architects designing erasure-coded clusters balance stripe width against recovery bandwidth so that simultaneous node failures never trigger cascading rebuild storms. Deterministic placement rings minimize metadata traffic while preserving uniform disk utilization across heterogeneous hardware racks.",
]

NEEDLES_10 = [
    ("In the Northern Archive log, Captain Elena Vance recorded the brass compass serial number as 318-DELTA near Beacon Seven.",
     "\n\nQuestion: What was the brass compass serial number recorded by Captain Elena Vance?\nAnswer: The serial number was", ["318-delta"]),
    ("At the Zurich Cryogenics Institute, researchers measured a critical superconductor transition temperature of 138 Kelvin in cuprate crystals.",
     "\n\nQuestion: What critical transition temperature was measured at the Zurich Cryogenics Institute?\nAnswer: The temperature was", ["138 k", "138 kelvin", "138"]),
    ("During the Geneva Bio-Trial, enzyme variant K-742 demonstrated a catalytic half-life of 19 milliseconds under neutral pH.",
     "\n\nQuestion: What was the catalytic half-life of enzyme variant K-742 in the Geneva Bio-Trial?\nAnswer: The half-life was", ["19 ms", "19 millisecond", "19"]),
    ("The orbital telemetry relay assigned to Satellite Orion-9 operates on an uplink frequency of 442 MHz above the Pacific.",
     "\n\nQuestion: What uplink frequency does Satellite Orion-9 operate on?\nAnswer: The uplink frequency is", ["442 mhz", "442"]),
    ("Under the Reykjavik Geothermal Project, Borehole Beta reached a basal rock temperature of 312 Celsius at three kilometers depth.",
     "\n\nQuestion: What basal rock temperature did Borehole Beta reach in the Reykjavik Geothermal Project?\nAnswer: The temperature was", ["312 c", "312"]),
    ("In the Kyoto Optics Registry, mirror substrate M-504 achieved a surface flatness tolerance of 7 nanometers across its aperture.",
     "\n\nQuestion: What surface flatness tolerance did mirror substrate M-504 achieve in the Kyoto Optics Registry?\nAnswer: The tolerance was", ["7 nm", "7 nanometer", "7"]),
    ("The Atacama Radio Consortium cataloged pulsar PSR-881 with a rotation period of 64 milliseconds during winter observations.",
     "\n\nQuestion: What rotation period was cataloged for pulsar PSR-881 by the Atacama Radio Consortium?\nAnswer: The rotation period was", ["64 ms", "64 millisecond", "64"]),
    ("At the Oslo Maritime Foundry, hull alloy Titanium-V6 withstood a hydrostatic test pressure of 920 bars without micro-fractures.",
     "\n\nQuestion: What hydrostatic test pressure did hull alloy Titanium-V6 withstand at the Oslo Maritime Foundry?\nAnswer: It withstood", ["920 bar", "920"]),
    ("In the Montreal Quantum Bench, resonator cavity Q-29 maintained a coherence time of 415 microseconds at millikelvin temperatures.",
     "\n\nQuestion: What coherence time did resonator cavity Q-29 maintain in the Montreal Quantum Bench?\nAnswer: The coherence time was", ["415 microsecond", "415 us", "415 µs", "415"]),
    ("According to the Lisbon Seismic Bulletin, deep sensor Station-14 detected a shear wave velocity of 5840 meters per second.",
     "\n\nQuestion: What shear wave velocity did Station-14 detect in the Lisbon Seismic Bulletin?\nAnswer: The velocity was", ["5840"]),
]

RULER_SEGMENTS = [
    FILLERS[0], "MEMORY LOG: Assign VAR_A1 = 7492.",
    FILLERS[1], "MEMORY LOG: Assign CODE_X = 9041.",
    FILLERS[2], "MEMORY LOG: Assign VAR_A2 = 3815.",
    FILLERS[3], "FIELD FACT: Captain Elena Vance discovered brass compass 318-DELTA near Beacon Seven.",
    FILLERS[4], "MEMORY LOG: Assign CODE_Y = CODE_X.",
    FILLERS[5], "FIELD FACT: Zurich Cryogenics Institute measured a transition temperature of 138 Kelvin.",
    FILLERS[0], "MEMORY LOG: Assign VAR_B1 = VAR_A1.",
    FILLERS[1], "MEMORY LOG: Assign VAR_B2 = VAR_A2.",
    FILLERS[2], "MEMORY LOG: Assign CODE_Z = CODE_Y.",
    FILLERS[3], "FIELD FACT: Satellite Orion-9 operates on uplink frequency 442 MHz above the Pacific.",
    FILLERS[4],
]

RULER_TASKS = [
    ("\n\nQuestion: Following the variable assignments in the MEMORY LOG, what is the exact numeric value of VAR_B1?\nAnswer: VAR_B1 =", ["7492"]),
    ("\n\nQuestion: Following the variable assignments in the MEMORY LOG, what is the exact numeric value of VAR_B2?\nAnswer: VAR_B2 =", ["3815"]),
    ("\n\nQuestion: Following the variable assignments in the MEMORY LOG, what is the exact numeric value of CODE_Z?\nAnswer: CODE_Z =", ["9041"]),
    ("\n\nQuestion: What was the serial number of the brass compass discovered by Captain Elena Vance?\nAnswer: The serial number was", ["318-delta"]),
    ("\n\nQuestion: What transition temperature was measured at Zurich Cryogenics Institute?\nAnswer: The temperature was", ["138"]),
    ("\n\nQuestion: What uplink frequency does Satellite Orion-9 operate on?\nAnswer: The uplink frequency is", ["442"]),
]


def get_kv(pkv, li):
    if hasattr(pkv, "layers"):
        return pkv.layers[li].keys, pkv.layers[li].values
    return pkv.key_cache[li], pkv.value_cache[li]


def clone_full(pkv):
    c = DynamicCache()
    n = len(pkv.layers) if hasattr(pkv, "layers") else len(pkv)
    for li in range(n):
        K, V = get_kv(pkv, li)
        c.update(K.clone(), V.clone(), li)
    return c


def build_evicted(pkv, idx_list):
    c = DynamicCache()
    for li, idx in enumerate(idx_list):
        K, V = get_kv(pkv, li)
        ie = idx.unsqueeze(0).unsqueeze(-1).expand(1, -1, -1, K.shape[-1])
        c.update(torch.gather(K, 2, ie).contiguous(), torch.gather(V, 2, ie).contiguous(), li)
    return c


@torch.no_grad()
def extract_all(model, ids, H, device):
    out = model(input_ids=ids, output_attentions=True, use_cache=True)
    pkv = out.past_key_values
    L = ids.shape[1]
    pos = torch.arange(L, device=device, dtype=torch.float32)
    pos_1, age_1, sink_1 = pos / float(L), (float(L - 1) - pos) / float(L), (pos < 4).float()
    feats = []
    for li, att in enumerate(out.attentions):
        a = att[0].float()
        K, V = get_kv(pkv, li)
        Kf, Vf = K[0].float(), V[0].float()
        H_q, H_kv = a.shape[0], Kf.shape[0]
        ag = a.view(H_kv, H_q // H_kv, L, L).mean(dim=1)
        win16 = ag[:, -16:, :].mean(dim=1)
        snapkv = F.avg_pool1d(win16.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)
        snapkv[:, -16:] = 1e6
        n_pg = (L + 7) // 8
        Kp = F.pad(Kf, (0, 0, 0, n_pg * 8 - L)).view(H_kv, n_pg, 8, Kf.shape[-1])
        feats.append({
            "pos_norm": pos_1.unsqueeze(0).expand(H_kv, -1),
            "age_norm": age_1.unsqueeze(0).expand(H_kv, -1),
            "is_sink": sink_1.unsqueeze(0).expand(H_kv, -1),
            "attn_sum": ag.sum(dim=1),
            "attn_win4": ag[:, -4:, :].mean(dim=1),
            "snapkv_full": snapkv,
            "k_norm": Kf.norm(dim=-1),
            "v_norm": Vf.norm(dim=-1),
            "K_2bit": wht_quant_dequant(Kf, H, bits=2).float(),
            "K_min": Kp.min(dim=2).values,
            "K_max": Kp.max(dim=2).values,
        })
    del out
    torch.cuda.empty_cache()
    return pkv, feats


@torch.no_grad()
def query_scores(model, tok, q_text, feats, L, device):
    q_ids = tok(q_text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    qv, hooks = {}, []
    for li, layer in enumerate(model.model.layers):
        def _mk(i):
            def _hk(_m, _i, o): qv[i] = o[0].float()
            return _hk
        hooks.append(layer.self_attn.q_proj.register_forward_hook(_mk(li)))
    pids = torch.arange(L, L + q_ids.shape[1], device=device).unsqueeze(0)
    _ = model(input_ids=q_ids, position_ids=pids, use_cache=False)
    for h in hooks: h.remove()
    cos, sin = model.model.rotary_emb(qv[0].new_empty(1, q_ids.shape[1], feats[0]["K_2bit"].shape[-1]), pids)
    rels, quests = [], []
    for li, d in enumerate(feats):
        K2 = d["K_2bit"]
        H_kv, _, D = K2.shape
        Q = qv[li].view(1, q_ids.shape[1], -1, D).transpose(1, 2)
        Qr, _ = apply_rotary_pos_emb(Q, Q, cos, sin)
        Qg = Qr[0].view(H_kv, -1, q_ids.shape[1], D)
        lg = torch.einsum("hgqd,hld->hgql", Qg, K2) / (D ** 0.5)
        lg[..., :4] = -1e4
        pr = F.softmax(lg, dim=-1).mean(dim=1)
        rl = pr.max(dim=1).values
        rels.append(rl + 0.6 * F.avg_pool1d(rl.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1))
        Qm = Qg.mean(dim=1)[:, -4:, :]
        ub = torch.einsum("hqd,hpd->hqp", torch.clamp(Qm, min=0.0), d["K_max"]) + torch.einsum("hqd,hpd->hqp", torch.clamp(Qm, max=0.0), d["K_min"])
        quests.append(ub.max(dim=1).values)
    return rels, quests


@torch.no_grad()
def greedy_ans(model, tok, cache, q_text, L, device, max_new=12):
    q_ids = tok(q_text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    pos = L
    for i in range(q_ids.shape[1]):
        out = model(
            input_ids=q_ids[:, i:i+1], past_key_values=cache,
            cache_position=torch.tensor([pos], device=device, dtype=torch.long),
            position_ids=torch.tensor([[pos]], device=device, dtype=torch.long),
            use_cache=True,
        )
        cache = out.past_key_values
        pos += 1
        nt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    gen = [nt.item()]
    for _ in range(max_new - 1):
        out = model(
            input_ids=nt, past_key_values=cache,
            cache_position=torch.tensor([pos], device=device, dtype=torch.long),
            position_ids=torch.tensor([[pos]], device=device, dtype=torch.long),
            use_cache=True,
        )
        cache = out.past_key_values
        pos += 1
        nt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen.append(nt.item())
        if nt.item() == tok.eos_token_id: break
    return tok.decode(gen, skip_special_tokens=True).replace("\n", " ").strip()


def run_suite(name, model, tok, doc, tasks, H, device):
    ids = tok(doc, return_tensors="pt")["input_ids"].to(device)
    L = ids.shape[1]
    pkv_full, feats = extract_all(model, ids, H, device)
    q_data = [query_scores(model, tok, q, feats, L, device) for q, _ in tasks]
    cfg = KillKVConfig(active_kv_frac=0.10)

    print(f"\n=== {name} (L={L} tokens) ===", flush=True)
    methods = [
        ("Full Cache (100% VRAM - Oracle)", "full", 1.00),
        ("StreamingLLM (20% VRAM)", "streaming", 0.20),
        ("H2O (20% VRAM)", "h2o", 0.20),
        ("SnapKV-Full (win16+pool, 20% VRAM)", "snapkv", 0.20),
        ("Quest ICML'24 (10% KV + 12.5% meta = 22.5%)", "quest", 0.10),
        ("KillKV V2 (10% KV + 6% WHT2b = 16.0%)", "killkv", 0.10),
    ]
    for mname, mode, frac in methods:
        B = max(32, int(round(L * frac)))
        Bp = max(4, B // 8)
        hits, flags = 0, []
        for qi, (q_txt, exps) in enumerate(tasks):
            if mode == "full":
                cache = clone_full(pkv_full)
            else:
                if mode == "killkv":
                    top_p_list = select_killkv_pages(feats, q_data[qi][0], L, cfg)
                    tk = []
                    for li, tp in enumerate(top_p_list):
                        H_kv = tp.shape[0]
                        idx = (tp.unsqueeze(-1) * 8 + torch.arange(8, device=device).view(1, 1, 8)).view(H_kv, -1).clamp(max=L - 1)
                        idx, _ = torch.sort(idx, dim=-1)
                        tk.append(idx)
                else:
                    tk = []
                    for li, d in enumerate(feats):
                        H_kv = d["attn_sum"].shape[0]
                        if mode == "streaming":
                            idx = torch.topk(d["is_sink"] * 1e6 + d["pos_norm"], k=B, dim=-1).indices
                        elif mode == "h2o":
                            idx = torch.topk(d["attn_sum"], k=B, dim=-1).indices
                        elif mode == "snapkv":
                            idx = torch.topk(d["snapkv_full"], k=B, dim=-1).indices
                        else:
                            psc = q_data[qi][1][li].clone()
                            psc[:, 0], psc[:, -1] = 1e6, 1e6
                            tp = torch.topk(psc, k=Bp, dim=-1).indices
                            idx = (tp.unsqueeze(-1) * 8 + torch.arange(8, device=device).view(1, 1, 8)).view(H_kv, -1).clamp(max=L - 1)
                        idx, _ = torch.sort(idx, dim=-1)
                        tk.append(idx)
                cache = build_evicted(pkv_full, tk)
            ans = greedy_ans(model, tok, cache, q_txt, L, device)
            ok = any(e in ans.lower() for e in exps)
            hits += int(ok)
            flags.append("OK" if ok else "--")
        tot = len(tasks)
        print(f"  {mname:45s} | {hits:2d}/{tot} ({hits*100//tot:3d}%) | {' '.join(flags)}", flush=True)
    del pkv_full, feats, q_data
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    args = ap.parse_args()
    t0 = time.time()
    device = "cuda"
    print(f"=== KillKV OFFICIAL 7B/8B BENCHMARK ({args.model}, 4-bit NF4) ===", flush=True)
    bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, device_map="auto", attn_implementation="eager", use_kernels=False
    ).eval()
    H = build_hadamard(128, device)

    # Suite A: 10-Needle (L ~ 2000)
    chunks = []
    for i, (fact, _, _) in enumerate(NEEDLES_10):
        chunks.extend([FILLERS[i % len(FILLERS)], FILLERS[(i + 3) % len(FILLERS)], fact, FILLERS[(i + 5) % len(FILLERS)]])
    run_suite("SUITE A: 10-NEEDLE RETRIEVAL (5%..95%)", model, tok, "\n\n".join(chunks), [(q, e) for _, q, e in NEEDLES_10], H, device)

    # Suite B: RULER Multi-Hop VT + Multi-Turn
    run_suite("SUITE B: RULER MULTI-HOP VT (3) + MULTI-TURN (3)", model, tok, "\n\n".join(RULER_SEGMENTS), RULER_TASKS, H, device)
    print(f"\nCompletato in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
