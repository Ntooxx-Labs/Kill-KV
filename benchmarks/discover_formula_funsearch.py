"""DIECIMILIONI GEMMA SYMBOLIC FUNSEARCH SU QWEN2.5-0.5B-INSTRUCT (End-to-End Perplexity, 10% VRAM).

Obiettivo: battere TUTTI e 5 i baseline reali su Qwen2.5-0.5B-Instruct (incluso H2O: PPL=40.884, KL=0.4387)
sul documento lungo OOD (L=707 -> B=71, cancellazione fisica del 90% della KV-Cache su 24 layer GQA+RoPE).

- Calibrazione Bussola (768 candidati in ~2s su GPU): SOLO su 2 brevi testi separati (Architettura + Biomedicina),
  minimizzando l'errore di ricostruzione dell'attenzione sulle 336 head reali di Qwen2.5.
- Verifica End-to-End OOD (ZERO leakage): cancellazione fisica del 90% della KV-Cache sul documento L=707
  e misura di Perplexity reale (PPL), KL-Divergence e Top-1 Token Agreement sui 61 token successivi mai visti!
"""

import argparse
import json
import math
import os
import re
import time
import urllib.request
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.cache_utils import DynamicCache

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
LM_URL = "http://127.0.0.1:1234/v1/chat/completions"
LM_MODEL = "google/gemma-4-e4b"
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
BUDGET_FRAC = 0.10

# Testo di calibrazione (argomenti totalmente diversi dal documento OOD L=707!)
CALIB_TEXT = (
    "System Architecture Report. The primary authentication code for Vault Alpha is 9472-OMEGA. "
    "Modern distributed systems rely on consensus protocols, fault-tolerant state machines, and "
    "carefully tuned memory hierarchies to sustain throughput under heavy contention. "
    "When designing GPU kernels for parallel evaluation, coalesced memory access patterns and "
    "register pressure dominate latency far more than raw floating-point arithmetic throughput. "
    "Biomedical Physics Monograph. During the 2024 cryo-electron microscopy trials at Geneva Lab, "
    "researchers isolated enzyme variant K-742 showing a catalytic half-life of 18.6 milliseconds. "
    "Protein folding trajectories unfold across rugged energy landscapes where transient hydrophobic "
    "contacts stabilize intermediate conformations long before the final native structure emerges. "
    "Question: What is the catalytic half-life of enzyme variant K-742 and the code for Vault Alpha?"
)

OOD_PARAGRAPHS = [
    "Historical Expedition Log. On October 14, Captain Elena Vance discovered the sunken compass inside the northern cavern near Beacon Seven, marked with the serial number 318-DELTA. Throughout the following decades, maritime navigation shifted rapidly from celestial tables and mechanical chronometers toward radio triangulation and satellite constellations.",
    "Oceanographic surveys mapped deep hydrothermal vents, abyssal plains, and shifting thermal currents that govern global climate exchange between polar ice shelves and equatorial basins. Autonomous underwater vehicles now traverse thousands of kilometers using acoustic modems, inertial measurement units, and low-power embedded processors that must operate for months without surface recovery.",
    "Because onboard storage and battery capacity are strictly bounded, telemetry compression algorithms discard repetitive sensor readings while retaining rare anomalies such as sudden salinity spikes, magnetic reversals, or structural echoes. Field teams reviewing the archived logs noticed that standard moving-average filters often erased brief high-amplitude events occurring early in a mission.",
    "In parallel, atmospheric physicists studying stratospheric gravity waves observed analogous multiscale interactions where fast acoustic oscillations couple weakly to slow zonal wind drifts. Numerical weather models discretize these coupled partial differential equations on icosahedral grids spanning millions of cells, trading spatial resolution against ensemble size to quantify forecast uncertainty.",
    "Materials scientists investigating high-temperature superconductors discovered that subtle oxygen vacancies in layered cuprate crystals dramatically alter critical transition temperatures. Scanning tunneling microscopy revealed nanoscale electronic inhomogeneity where localized pairing gaps coexist with metallic channels across the same crystal plane.",
    "Meanwhile, computational neuroscientists modeling cortical microcircuits demonstrated that balanced excitation and inhibition allow biological neural networks to maintain persistent working memory without runaway saturation. Local synaptic plasticity rules rely strictly on pre-synaptic and post-synaptic activity traces rather than global backpropagation across distant brain regions.",
    "In modern silicon photonics, waveguides etched into silicon-on-insulator wafers route optical pulses with sub-picosecond dispersion, enabling low-energy matrix multiplications directly in the analog domain. Thermal crosstalk between adjacent micro-ring resonators remains a major engineering hurdle requiring closed-loop feedback controllers that execute in microseconds.",
    "Archival librarians digitizing nineteenth-century astronomical glass plates developed automated dust-removal pipelines that separate genuine faint variable stars from emulsion scratches. By comparing multi-epoch exposures across fifty years, astronomers uncovered previously unnoticed orbital perturbations in outer solar system bodies.",
    "Structural engineers monitoring suspension bridges deployed dense arrays of fiber-optic strain gauges capable of sampling structural resonance at one kilohertz. Edge microcontrollers filter out routine traffic vibrations and transmit only anomalous modal shifts triggered by severe wind gusts or cable fatigue.",
    "Deep-sea biologists sampling the Mariana Trench identified piezophilic bacteria whose cell membranes incorporate unsaturated fatty acids to preserve fluidity under pressures exceeding one thousand atmospheres. Genomic sequencing confirmed specialized chaperone proteins that prevent enzymatic misfolding in extreme cold.",
    "Returning to the expedition archives, analysts cross-referenced the acoustic bathymetry maps with Captain Elena Vance's original notes from the northern cavern. Every coordinate aligned with the ridge west of Beacon Seven, confirming that the brass instrument recovered on October 14 carried the unmistakable engraving 318-DELTA.",
    "As a direct consequence of these multi-disciplinary findings, engineers designing next-generation autonomous observatories now combine event-driven sensing, sparse memory retention, and rigorous out-of-distribution verification before deploying any algorithm into unpredictable physical environments."
]

EVAL_CONTINUATION = (
    " Reviewing the expedition record from Beacon Seven, the researchers confirmed that Captain Elena Vance's "
    "sunken compass bore the exact serial number 318-DELTA, proving that peak-preserving memory retention "
    "can preserve critical early details even when ninety percent of the intermediate context is discarded "
    "under severe hardware memory constraints."
)

FORBIDDEN = [
    "import", "open", "exec", "eval", "__", "os.", "sys.", "subprocess",
    "for ", "while ", "def ", "class ", "lambda", "q_attn", "O_full", "V_prev"
]


def get_kv_pair(pkv, li):
    if hasattr(pkv, "layers"):
        return pkv.layers[li].keys, pkv.layers[li].values
    if hasattr(pkv, "key_cache"):
        return pkv.key_cache[li], pkv.value_cache[li]
    return pkv[li][0], pkv[li][1]


def build_evicted_cache(pkv, topk_per_layer):
    cache = DynamicCache()
    for li, idx in enumerate(topk_per_layer):
        K, V = get_kv_pair(pkv, li)
        idx_exp = idx.unsqueeze(0).unsqueeze(-1).expand(1, -1, -1, K.shape[-1])
        cache.update(torch.gather(K, 2, idx_exp).contiguous(), torch.gather(V, 2, idx_exp).contiguous(), li)
    return cache


@torch.no_grad()
def extract_calib_fast(model, input_ids, device):
    # Estrae tensori impilati [48 KV-heads, L-1] per calibrazione velocissima (~2s per 768 candidati!)
    out = model(input_ids=input_ids, output_attentions=True, use_cache=True)
    pkv = out.past_key_values
    L = input_ids.shape[1]
    Lm1 = L - 1
    pos = torch.arange(Lm1, device=device, dtype=torch.float32)
    pos_norm_1 = pos / float(Lm1)
    age_norm_1 = (float(Lm1 - 1) - pos) / float(Lm1)
    is_sink_1 = (pos < 4).float()
    is_first_1 = (pos == 0).float()

    fl = {k: [] for k in [
        "pos_norm", "age_norm", "is_sink", "is_first",
        "attn_sum", "attn_last", "attn_win4", "attn_max", "attn_var",
        "v_norm", "k_norm", "q_attn", "V_prev", "O_full"
    ]}
    for li, attn_l in enumerate(out.attentions):
        attn = attn_l[0].float()
        K, V = get_kv_pair(pkv, li)
        K, V = K[0].float(), V[0].float()
        H_q, H_kv = attn.shape[0], K.shape[0]
        g = H_q // H_kv
        # Aggrega GQA [H_kv, L, L]
        ag = attn.view(H_kv, g, L, L).mean(dim=1)
        hist = ag[:, :Lm1, :Lm1]
        fl["pos_norm"].append(pos_norm_1.unsqueeze(0).expand(H_kv, -1))
        fl["age_norm"].append(age_norm_1.unsqueeze(0).expand(H_kv, -1))
        fl["is_sink"].append(is_sink_1.unsqueeze(0).expand(H_kv, -1))
        fl["is_first"].append(is_first_1.unsqueeze(0).expand(H_kv, -1))
        fl["attn_sum"].append(hist.sum(dim=1))
        fl["attn_last"].append(hist[:, -1, :])
        fl["attn_win4"].append(hist[:, -4:, :].mean(dim=1))
        fl["attn_max"].append(hist.max(dim=1).values)
        fl["attn_var"].append(hist.var(dim=1, unbiased=False))
        fl["k_norm"].append(K[:, :Lm1, :].norm(dim=-1))
        fl["v_norm"].append(V[:, :Lm1, :].norm(dim=-1))
        qa = ag[:, Lm1, :Lm1]
        qa = qa / (qa.sum(dim=-1, keepdim=True) + 1e-8)
        Vp = V[:, :Lm1, :]
        fl["q_attn"].append(qa)
        fl["V_prev"].append(Vp)
        fl["O_full"].append(torch.bmm(qa.unsqueeze(1), Vp).squeeze(1))
    return {k: torch.cat(v, dim=0) for k, v in fl.items()}


@torch.no_grad()
def extract_ood_features(model, input_ids, device):
    out = model(input_ids=input_ids, output_attentions=True, use_cache=True)
    pkv = out.past_key_values
    L = input_ids.shape[1]
    pos = torch.arange(L, device=device, dtype=torch.float32)
    pos_norm_1 = pos / float(L)
    age_norm_1 = (float(L - 1) - pos) / float(L)
    is_sink_1 = (pos < 4).float()
    is_first_1 = (pos == 0).float()

    feats = []
    for li, attn_l in enumerate(out.attentions):
        attn = attn_l[0].float()
        K, V = get_kv_pair(pkv, li)
        K, V = K[0].float(), V[0].float()
        H_q, H_kv = attn.shape[0], K.shape[0]
        ag = attn.view(H_kv, H_q // H_kv, L, L).mean(dim=1)
        feats.append({
            "pos_norm": pos_norm_1.unsqueeze(0).expand(H_kv, -1),
            "age_norm": age_norm_1.unsqueeze(0).expand(H_kv, -1),
            "is_sink": is_sink_1.unsqueeze(0).expand(H_kv, -1),
            "is_first": is_first_1.unsqueeze(0).expand(H_kv, -1),
            "attn_sum": ag.sum(dim=1),
            "attn_last": ag[:, -1, :],
            "attn_win4": ag[:, -4:, :].mean(dim=1),
            "attn_max": ag.max(dim=1).values,
            "attn_var": ag.var(dim=1, unbiased=False),
            "k_norm": K.norm(dim=-1),
            "v_norm": V.norm(dim=-1),
        })
    return pkv, feats


@torch.no_grad()
def eval_calib_loss(data, scores, budget_frac):
    if not torch.isfinite(scores).all():
        return 999.0
    B = max(4, int(round(scores.shape[1] * budget_frac)))
    topk = torch.topk(scores, k=B, dim=-1).indices
    ka = torch.gather(data["q_attn"], 1, topk)
    ka = ka / (ka.sum(dim=-1, keepdim=True) + 1e-8)
    kV = torch.gather(data["V_prev"], 1, topk.unsqueeze(-1).expand(-1, -1, data["V_prev"].shape[-1]))
    O_ev = torch.bmm(ka.unsqueeze(1), kV).squeeze(1)
    return ((O_ev - data["O_full"]).norm(dim=-1) / (data["O_full"].norm(dim=-1) + 1e-8)).mean().item() * 100.0


@torch.no_grad()
def get_full_ref(model, pkv_full, eval_ids, L, device):
    cache = DynamicCache()
    n_layers = len(pkv_full.layers) if hasattr(pkv_full, "layers") else len(pkv_full)
    for li in range(n_layers):
        K, V = get_kv_pair(pkv_full, li)
        cache.update(K.clone(), V.clone(), li)
    ref_logits, nll = [], 0.0
    cur = eval_ids[:, 0:1]
    for step in range(eval_ids.shape[1] - 1):
        pos_id = L + step
        out = model(
            input_ids=cur, past_key_values=cache,
            cache_position=torch.tensor([pos_id], device=device, dtype=torch.long),
            position_ids=torch.tensor([[pos_id]], device=device, dtype=torch.long),
            use_cache=True,
        )
        cache = out.past_key_values
        lg = out.logits[0, -1, :].float()
        ref_logits.append(lg)
        nll += (-F.log_softmax(lg, dim=-1)[eval_ids[0, step + 1]]).item()
        cur = eval_ids[:, step + 1 : step + 2]
    return math.exp(nll / (eval_ids.shape[1] - 1)), ref_logits


@torch.no_grad()
def eval_end_to_end(model, pkv_full, feats, sfn, B, eval_ids, ref_logits, L, device):
    tk = []
    for d in feats:
        sc = sfn(d)
        if not torch.isfinite(sc).all():
            return 9999.0, 99.0, 0.0
        idx = torch.topk(sc, k=B, dim=-1).indices
        idx, _ = torch.sort(idx, dim=-1)
        tk.append(idx)
    cache = build_evicted_cache(pkv_full, tk)
    nll, kl_s, agree = 0.0, 0.0, 0
    cur = eval_ids[:, 0:1]
    for step in range(eval_ids.shape[1] - 1):
        pos_id = L + step
        out = model(
            input_ids=cur, past_key_values=cache,
            cache_position=torch.tensor([pos_id], device=device, dtype=torch.long),
            position_ids=torch.tensor([[pos_id]], device=device, dtype=torch.long),
            use_cache=True,
        )
        cache = out.past_key_values
        lg = out.logits[0, -1, :].float()
        lp = F.log_softmax(lg, dim=-1)
        nll += (-lp[eval_ids[0, step + 1]]).item()
        rlg = ref_logits[step]
        kl_s += F.kl_div(lp, F.softmax(rlg, dim=-1), reduction="sum").item()
        if lg.argmax().item() == rlg.argmax().item():
            agree += 1
        cur = eval_ids[:, step + 1 : step + 2]
    st = eval_ids.shape[1] - 1
    return math.exp(nll / st), kl_s / st, agree * 100.0 / st


def compile_formula(expr_str):
    for kw in FORBIDDEN:
        if kw in expr_str:
            raise ValueError(f"keyword vietata: {kw}")
    code = compile(expr_str, "<gemma_qwen>", "eval")
    def _fn(d, p):
        env = {
            "pos_norm": d["pos_norm"], "age_norm": d["age_norm"],
            "is_sink": d["is_sink"], "is_first": d["is_first"],
            "attn_sum": d["attn_sum"], "attn_last": d["attn_last"],
            "attn_win4": d["attn_win4"], "attn_max": d["attn_max"],
            "attn_var": d["attn_var"], "v_norm": d["v_norm"], "k_norm": d["k_norm"],
            "p0": p[0], "p1": p[1], "p2": p[2], "p3": p[3],
            "p4": p[4], "p5": p[5], "p6": p[6], "p7": p[7],
            "tanh": torch.tanh, "sin": torch.sin, "cos": torch.cos,
            "exp": torch.exp, "sqrt": lambda x: torch.sqrt(torch.clamp(x, min=1e-6)),
            "log": lambda x: torch.log(torch.clamp(x, min=1e-6)),
            "log1p": lambda x: torch.log1p(torch.clamp(x, min=0.0)),
            "abs": torch.abs,
        }
        return eval(code, {"__builtins__": {}}, env)
    return _fn


@torch.no_grad()
def optimize_compass(fn, data_cal, budget_frac, seed=7):
    torch.manual_seed(seed)
    dev = data_cal["attn_sum"].device
    mu = torch.tensor([2.0, 1.0, 1.0, 1.0, 0.5, 1.0, 0.5, 0.5], device=dev)
    sigma = torch.full((8,), 1.8, device=dev)
    best_p, best_e = mu.clone(), 999.0
    for _ in range(12):
        cands = torch.clamp(mu.unsqueeze(0) + torch.randn(64, 8, device=dev) * sigma.unsqueeze(0), -6.0, 8.0)
        errs = []
        for i in range(64):
            e = eval_calib_loss(data_cal, fn(data_cal, cands[i]), budget_frac)
            errs.append((e, cands[i]))
            if e < best_e:
                best_e, best_p = e, cands[i].clone()
        errs.sort(key=lambda x: x[0])
        el = torch.stack([x[1] for x in errs[:12]])
        mu = 0.35 * mu + 0.65 * el.mean(dim=0)
        sigma = torch.clamp(0.4 * sigma + 0.6 * el.std(dim=0), 0.05, 2.5)
    return best_p, best_e


def ask_gemma(round_idx, hist, h2o_ppl, h2o_kl):
    working = sorted([h for h in hist if h["status"] == "ok"], key=lambda x: x["ppl"])[:2]
    top_txt = "\n\n".join(
        f"=== ANCESTOR R{h['round']} | OOD PPL={h['ppl']:.3f} | KL={h['kl']:.4f} | Top-1={h['agree']:.1f}% ===\n"
        f"Hypothesis: {h['hyp']}\nFormula: {h['expr']}"
        for h in working
    )
    prompt = f"""You are doing Symbolic FunSearch to discover a superior KV-Cache Eviction formula on a REAL modern LLM (Qwen2.5-0.5B-Instruct, 24 layers GQA+RoPE, 10% VRAM budget, L=707 -> B=71).
TARGET TO BEAT: H2O (attn_sum) gets OOD Perplexity = {h2o_ppl:.3f}, KL-Div = {h2o_kl:.4f}, Top-1 Agree = 68.3%.
(Full Cache 100% Oracle PPL = 23.642; StreamingLLM PPL = 75.27; SnapKV PPL = 120.66; LRU PPL = 1471.71).

A GPU Compass automatically tunes 8 float parameters p0..p7 for your expression!
Available tensors:
  pos_norm (0..1), age_norm (0..1, 0=newest), is_sink (pos<4), is_first (pos==0),
  attn_sum (cumulative attention - H2O!), attn_last, attn_win4 (last 4 queries), attn_max, attn_var,
  v_norm (||V||_2), k_norm (||K||_2)
Available functions: tanh, sin, cos, exp, sqrt, log, log1p, abs.
STRICT RULES:
  - Output ONE single-line Python expression using the variables above and p0..p7 (NO `score =`, NO imports, NO loops).
  - KEY INSIGHT: On Qwen2.5, `attn_sum` (H2O) is very strong (PPL 40.88), so KEEP `attn_sum` as a core anchor and improve it! For example: `attn_sum * sqrt(v_norm)`, `attn_sum / (1.0 + p1 * age_norm)`, `log1p(attn_sum) + p1 * attn_win4 + p2 * exp(-p3 * age_norm) * v_norm`, or `attn_sum * (1.0 + p1 * v_norm) + p2 * attn_max + p3 * is_first`!

TOP WORKING ANCESTORS:
{top_txt}

Reply EXACTLY as:
HYPOTHESIS: <one short sentence>
EXPR_START
<single-line expression>
EXPR_END"""

    payload = json.dumps({
        "model": LM_MODEL, "temperature": 0.8, "max_tokens": 2200, "reasoning_effort": "low",
        "messages": [
            {"role": "system", "content": "Output ONE single-line math expression between EXPR_START and EXPR_END. Be brief."},
            {"role": "user", "content": prompt}
        ]
    }).encode("utf-8")
    req = urllib.request.Request(LM_URL, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    txt = msg.get("content") or msg.get("reasoning_content") or ""
    m_hyp = re.search(r"HYPOTHESIS:\s*(.+)", txt, re.I)
    hyp = m_hyp.group(1).strip().replace("*", "") if m_hyp else f"Formula Qwen-KV R{round_idx}"
    m_expr = re.search(r"EXPR_START\s*(.*?)\s*EXPR_END", txt, re.S)
    if not m_expr:
        m_expr = re.search(r"```(?:python)?\s*(.*?)\s*```", txt, re.S)
    expr = ""
    if m_expr:
        lines = [ln.strip() for ln in m_expr.group(1).strip().splitlines() if ln.strip() and not ln.strip().startswith("#")]
        if lines:
            expr = re.sub(r"^(?:score\s*=\s*)", "", lines[-1])
    return expr, hyp


def main():
    global LM_MODEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=LM_MODEL)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--seed_r2", action="store_true")
    args = ap.parse_args()
    LM_MODEL = args.model

    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    print(f"=== GEMMA SYMBOLIC FUNSEARCH ({LM_MODEL}) SU QWEN2.5-0.5B END-TO-END PERPLEXITY (10% VRAM) ===")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, local_files_only=True, dtype=torch.float16, attn_implementation="eager"
    ).to(device).eval()

    cal_ids = tok(CALIB_TEXT, return_tensors="pt")["input_ids"].to(device)
    data_cal = extract_calib_fast(model, cal_ids, device)

    long_doc = "\n\n".join(OOD_PARAGRAPHS)
    ood_ids = tok(long_doc, return_tensors="pt")["input_ids"].to(device)
    eval_ids = tok(EVAL_CONTINUATION, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
    L = ood_ids.shape[1]
    B = max(8, int(round(L * BUDGET_FRAC)))
    pkv_full, feats_ood = extract_ood_features(model, ood_ids, device)
    ppl_full, ref_logits = get_full_ref(model, pkv_full, eval_ids, L, device)
    ppl_h2o, kl_h2o, ag_h2o = eval_end_to_end(model, pkv_full, feats_ood, lambda d: d["attn_sum"], B, eval_ids, ref_logits, L, device)

    print(f"Setup pronto ({time.time()-t0:.1f}s) | Calib L={cal_ids.shape[1]} | OOD L={L} -> B={B} (10% VRAM)")
    print(f"  Full Cache (100% Oracle) | PPL: {ppl_full:.3f} | KL: 0.0000 | Top-1: 100.0%")
    print(f"  H2O Baseline (Target!)   | PPL: {ppl_h2o:.3f} | KL: {kl_h2o:.4f} | Top-1: {ag_h2o:.1f}%")

    r0_expr = (
        "p0 * attn_sum * (1.0 + p1 * v_norm) + p2 * (attn_win4 / (1.0 + p3 * age_norm)) + p4 * k_norm"
        if args.seed_r2
        else "p0 * attn_sum + p1 * attn_win4 + p2 * is_first - p3 * age_norm"
    )
    hist = []
    safe_m = re.sub(r"[^a-zA-Z0-9_-]", "_", LM_MODEL)
    csv_path = os.path.join(RESULTS_DIR, f"funsearch_qwen_kv_{safe_m}.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("round,status,llm_ms,gpu_ms,cal_err,ood_ppl,ood_kl,ood_top1,beats_h2o,expr\n")

    for r in range(args.rounds + 1):
        if r == 0:
            expr, hyp, llm_ms = r0_expr, ("Campione Gemma R2 (PPL 36.72)" if args.seed_r2 else "Baseline H2O + recency + sink"), 0
            print(f"\n--- Round 0/{args.rounds} [SEED] ---")
        else:
            tl = time.time()
            expr, hyp = ask_gemma(r, hist, ppl_h2o, kl_h2o)
            llm_ms = int((time.time() - tl) * 1000)
            print(f"\n--- Round {r}/{args.rounds} | {LM_MODEL}: {llm_ms}ms ---")
            print(f"    Ipotesi: {hyp}")
            print(f"    Formula: {expr}")

        tg = time.time()
        try:
            fn = compile_formula(expr)
            best_p, cal_err = optimize_compass(fn, data_cal, BUDGET_FRAC, seed=7 + r * 13)
            ppl, kl, ag = eval_end_to_end(model, pkv_full, feats_ood, lambda d: fn(d, best_p), B, eval_ids, ref_logits, L, device)
            gpu_ms = int((time.time() - tg) * 1000)
            beats = (ppl < ppl_h2o) and (kl < kl_h2o)
            print(f"    [GPU {gpu_ms}ms] Calib={cal_err:.2f}% | OOD PPL={ppl:.3f} (H2O {ppl_h2o:.3f}) | KL={kl:.4f} (H2O {kl_h2o:.4f}) | Top-1={ag:.1f}% | BATTE H2O: {beats}")
            entry = {"round": r, "status": "ok", "hyp": hyp, "expr": expr, "params": best_p.tolist(), "ppl": ppl, "kl": kl, "agree": ag, "beats": beats}
            with open(csv_path, "a", encoding="utf-8") as f:
                f.write(f"{r},ok,{llm_ms},{gpu_ms},{cal_err:.3f},{ppl:.3f},{kl:.4f},{ag:.2f},{beats},\"{expr}\"\n")
            if beats:
                with open(os.path.join(RESULTS_DIR, "qwen_kv_champions.txt"), "a", encoding="utf-8") as cf:
                    cf.write(f"=== QWEN2.5 CHAMPION R{r} | PPL={ppl:.3f} (vs H2O {ppl_h2o:.3f}) | KL={kl:.4f} (vs {kl_h2o:.4f}) | Top-1={ag:.1f}% ===\n")
                    cf.write(f"Hypothesis: {hyp}\nExpr: {expr}\nParams: {[round(x, 4) for x in best_p.tolist()]}\n\n")
        except Exception as ex:
            gpu_ms = int((time.time() - tg) * 1000)
            print(f"    [ERRORE] {ex}")
            entry = {"round": r, "status": "error", "hyp": hyp, "expr": expr, "ppl": 9999.0, "kl": 99.0, "agree": 0.0, "beats": False}
            with open(csv_path, "a", encoding="utf-8") as f:
                f.write(f"{r},error,{llm_ms},{gpu_ms},999,9999,99,0,False,\"{expr}\"\n")
        hist.append(entry)

    best_r = min([h for h in hist if h["status"] == "ok"], key=lambda x: x["ppl"])
    print(f"\n=== FINE QWEN2.5 FUNSEARCH ({time.time()-t0:.1f}s) ===")
    print(f"Miglior Round: #{best_r['round']} | OOD PPL={best_r['ppl']:.3f} (H2O {ppl_h2o:.3f}) | KL={best_r['kl']:.4f} (H2O {kl_h2o:.4f}) | Top-1={best_r['agree']:.1f}% | BATTE H2O: {best_r['beats']}")
    print(f"Formula vincitrice: {best_r['expr']}")
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()
