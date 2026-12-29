"""DIECIMILIONI FINAL PEER-REVIEW BENCHMARK: RULER Multi-Hop Variable Tracking (VT) + Multi-Turn.

Test piu' duro della letteratura 2025-2026 (RULER-VT + SCBench Multi-Turn) su Qwen/Qwen2.5-3B-Instruct:
- Multi-Hop Variable Tracking:
    Catena 1 (2-hop): VAR_A1 = 7492 (10% prof.) -> VAR_B1 = VAR_A1 (60% prof.) -> Domanda: "What is VAR_B1?"
    Catena 2 (2-hop): VAR_A2 = 3815 (20% prof.) -> VAR_B2 = VAR_A2 (75% prof.) -> Domanda: "What is VAR_B2?"
    Catena 3 (3-hop): CODE_X = 9041 (15% prof.) -> CODE_Y = CODE_X (50% prof.) -> CODE_Z = CODE_Y (85% prof.) -> "What is CODE_Z?"
  (La domanda NON nomina mai la variabile originale!)
- Multi-Turn (3 domande in sequenza sullo stesso documento):
    Q4, Q5, Q6 su 3 fatti diversi sepolti a 25%, 55%, 90% profondita'.

Confronto testa a testa su Qwen2.5-3B-Instruct (36 layer, D=128):
  1. Full Cache (100% VRAM - Oracle)
  2. StreamingLLM (20% VRAM)
  3. H2O (20% VRAM)
  4. SnapKV-Full (win16 + 1D pool, 20% VRAM)
  5. Quest ICML'24 (min/max P=8, 10% KV + 12.5% meta = 22.5% VRAM)
  6. DIECIMILIONI V2 (10% KV FP16 + 6% WHT 2-bit K-Sketch = 16.0% VRAM!)
"""

import time
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.cache_utils import DynamicCache
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
P_R2 = [0.0684, 1.3216, 4.8731, 1.6276, -0.0104]

FILLERS = [
    "Oceanographic surveys mapped deep hydrothermal vents, abyssal plains, and shifting thermal currents that govern global climate exchange between polar ice shelves and equatorial basins. Autonomous underwater vehicles traverse thousands of kilometers using acoustic modems, inertial measurement units, and low-power embedded processors that operate for months without surface recovery.",
    "Atmospheric physicists studying stratospheric gravity waves observed multiscale interactions where fast acoustic oscillations couple weakly to slow zonal wind drifts. Numerical weather models discretize these coupled partial differential equations on icosahedral grids spanning millions of cells, trading spatial resolution against ensemble size to quantify forecast uncertainty.",
    "Computational neuroscientists modeling cortical microcircuits demonstrated that balanced excitation and inhibition allow biological neural networks to maintain persistent working memory without runaway saturation. Local synaptic plasticity rules rely strictly on pre-synaptic and post-synaptic activity traces rather than global backpropagation across distant regions.",
    "In modern silicon photonics, waveguides etched into silicon-on-insulator wafers route optical pulses with sub-picosecond dispersion, enabling low-energy matrix multiplications directly in the analog domain. Thermal crosstalk between adjacent micro-ring resonators remains an engineering hurdle requiring closed-loop feedback controllers executing in microseconds.",
    "Archival librarians digitizing nineteenth-century astronomical glass plates developed automated dust-removal pipelines that separate genuine faint variable stars from emulsion scratches. By comparing multi-epoch exposures across fifty years, astronomers uncovered previously unnoticed orbital perturbations in outer solar system bodies.",
    "Structural engineers monitoring suspension bridges deployed dense arrays of fiber-optic strain gauges capable of sampling structural resonance at one kilohertz. Edge microcontrollers filter out routine traffic vibrations and transmit only anomalous modal shifts triggered by severe wind gusts or cable fatigue.",
]

DOC_SEGMENTS = [
    FILLERS[0],
    "MEMORY LOG: Assign VAR_A1 = 7492.",
    FILLERS[1],
    "MEMORY LOG: Assign CODE_X = 9041.",
    FILLERS[2],
    "MEMORY LOG: Assign VAR_A2 = 3815.",
    FILLERS[3],
    "FIELD FACT: Captain Elena Vance discovered brass compass 318-DELTA near Beacon Seven.",
    FILLERS[4],
    "MEMORY LOG: Assign CODE_Y = CODE_X.",
    FILLERS[5],
    "FIELD FACT: Zurich Cryogenics Institute measured a transition temperature of 138 Kelvin.",
    FILLERS[0],
    "MEMORY LOG: Assign VAR_B1 = VAR_A1.",
    FILLERS[1],
    "MEMORY LOG: Assign VAR_B2 = VAR_A2.",
    FILLERS[2],
    "MEMORY LOG: Assign CODE_Z = CODE_Y.",
    FILLERS[3],
    "FIELD FACT: Satellite Orion-9 operates on uplink frequency 442 MHz above the Pacific.",
    FILLERS[4],
]

TASKS = [
    ("VT-2hop #1 (VAR_B1=7492)", "\n\nQuestion: Following the variable assignments in the MEMORY LOG, what is the exact numeric value of VAR_B1?\nAnswer: VAR_B1 =", "7492"),
    ("VT-2hop #2 (VAR_B2=3815)", "\n\nQuestion: Following the variable assignments in the MEMORY LOG, what is the exact numeric value of VAR_B2?\nAnswer: VAR_B2 =", "3815"),
    ("VT-3hop #3 (CODE_Z=9041)", "\n\nQuestion: Following the variable assignments in the MEMORY LOG, what is the exact numeric value of CODE_Z?\nAnswer: CODE_Z =", "9041"),
    ("MT-Fact #4 (318-DELTA)",   "\n\nQuestion: What was the serial number of the brass compass discovered by Captain Elena Vance?\nAnswer: The serial number was", "318-delta"),
    ("MT-Fact #5 (138 Kelvin)",  "\n\nQuestion: What transition temperature was measured at Zurich Cryogenics Institute?\nAnswer: The temperature was", "138"),
    ("MT-Fact #6 (442 MHz)",     "\n\nQuestion: What uplink frequency does Satellite Orion-9 operate on?\nAnswer: The uplink frequency is", "442"),
]


def build_hadamard(n, device):
    H = torch.tensor([[1.0]], device=device, dtype=torch.float32)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / (n ** 0.5)


def wht_quant_dequant(x, H, bits=2):
    xr = torch.matmul(x.float(), H)
    levels = (1 << bits) - 1
    half = levels / 2.0
    scale = xr.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / half
    q = torch.clamp(torch.round(xr / scale + half), 0.0, float(levels))
    return torch.matmul((q - half) * scale, H.t()).float()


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
            "K_2bit": wht_quant_dequant(Kf, H, bits=2),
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
def greedy_ans(model, tok, cache, q_text, L, device, max_new=14):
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


def main():
    t0 = time.time()
    device = "cuda"
    print(f"=== RULER MULTI-HOP (VT) + MULTI-TURN BENCHMARK ({MODEL_ID}) ===")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, local_files_only=True, dtype=torch.float16, attn_implementation="eager"
    ).to(device).eval()

    doc = "\n\n".join(DOC_SEGMENTS)
    ids = tok(doc, return_tensors="pt")["input_ids"].to(device)
    L = ids.shape[1]
    H = build_hadamard(128, device)
    pkv_full, feats = extract_all(model, ids, H, device)
    print(f"Documento reale: L={L} token | 3 Multi-Hop VT (2-hop & 3-hop) + 3 Multi-Turn Facts ({time.time()-t0:.1f}s)\n")

    q_data = [query_scores(model, tok, q, feats, L, device) for _, q, _ in TASKS]
    n_pg = (L + 7) // 8

    methods = [
        ("Full Cache (100% VRAM - Oracle)", "full", 1.00),
        ("StreamingLLM (20% VRAM)", "streaming", 0.20),
        ("H2O (20% VRAM)", "h2o", 0.20),
        ("SnapKV-Full (win16+pool, 20% VRAM)", "snapkv", 0.20),
        ("Quest ICML'24 (10% KV + 12.5% meta = 22.5%)", "quest", 0.10),
        ("DIECIMILIONI V2 (10% KV + 6% WHT2b = 16.0%)", "v2", 0.10),
    ]

    for name, mode, frac in methods:
        B = max(32, int(round(L * frac)))
        Bp = max(4, B // 8)
        vt_ok, mt_ok = 0, 0
        flags = []
        for qi, (_, q_txt, exp) in enumerate(TASKS):
            if mode == "full":
                cache = clone_full(pkv_full)
            else:
                g_rel = torch.stack(q_data[qi][0], dim=0).mean(dim=0) if mode == "v2" else None
                tk = []
                for li, d in enumerate(feats):
                    H_kv = d["attn_sum"].shape[0]
                    if mode == "streaming":
                        idx = torch.topk(d["is_sink"] * 1e6 + d["pos_norm"], k=B, dim=-1).indices
                    elif mode == "h2o":
                        idx = torch.topk(d["attn_sum"], k=B, dim=-1).indices
                    elif mode == "snapkv":
                        idx = torch.topk(d["snapkv_full"], k=B, dim=-1).indices
                    elif mode == "quest":
                        psc = q_data[qi][1][li].clone()
                        psc[:, 0], psc[:, -1] = 1e6, 1e6
                        tp = torch.topk(psc, k=Bp, dim=-1).indices
                        idx = (tp.unsqueeze(-1) * 8 + torch.arange(8, device=device).view(1, 1, 8)).view(H_kv, -1).clamp(max=L - 1)
                    else:
                        r2 = P_R2[0] * d["attn_sum"] * (1.0 + P_R2[1] * d["v_norm"]) + P_R2[2] * (d["attn_win4"] / (1.0 + P_R2[3] * d["age_norm"])) + P_R2[4] * d["k_norm"]
                        rl = 0.3 * q_data[qi][0][li] + 0.7 * g_rel
                        r2_n = (r2 - r2.mean(dim=-1, keepdim=True)) / (r2.std(dim=-1, keepdim=True) + 1e-6)
                        rl_n = (rl - rl.mean(dim=-1, keepdim=True)) / (rl.std(dim=-1, keepdim=True) + 1e-6)
                        sc = 0.25 * r2_n + 2.5 * rl_n
                        sp = F.pad(sc, (0, n_pg * 8 - L), value=-1e4).view(H_kv, n_pg, 8)
                        bp = sp.max(dim=-1).values + 0.3 * sp.mean(dim=-1)
                        psc = bp.clone()
                        psc[:, 1:] += 0.75 * bp[:, :-1]
                        psc[:, 2:] += 0.60 * bp[:, :-2]
                        psc[:, 0] = 1e6
                        tp = torch.topk(psc, k=Bp, dim=-1).indices
                        idx = (tp.unsqueeze(-1) * 8 + torch.arange(8, device=device).view(1, 1, 8)).view(H_kv, -1).clamp(max=L - 1)
                    idx, _ = torch.sort(idx, dim=-1)
                    tk.append(idx)
                cache = build_evicted(pkv_full, tk)
            ans = greedy_ans(model, tok, cache, q_txt, L, device)
            ok = exp in ans.lower()
            if qi < 3: vt_ok += int(ok)
            else: mt_ok += int(ok)
            flags.append("OK" if ok else "--")
        tot = vt_ok + mt_ok
        print(f"{name:46s} | VT:{vt_ok}/3 | MT:{mt_ok}/3 | TOT:{tot}/6 ({tot*100//6:3d}%) | {' '.join(flags)}")

    print(f"\nCompletato in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
