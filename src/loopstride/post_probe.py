"""Post-Training Span-Stratified Mechanistic Probe (Figure 4 Data):

Separates:
  1. `prog_spans` (explicit math expressions & `\\boxed{}` payload tokens; non-math text is NEVER marked prog)
     -> measures cross-loop NLL reduction `(NLL_r1 - NLL_r4) / NLL_r1`
  2. `anchor_spans` (prose transitions & `</think>`) -> measures loop-2 vs loop-4 top-1 agreement
  3. `low_gain_tokens_per_problem`: positions with `(NLL_r2 - NLL_r4) < 0.05` on self-generated prefixes
  4. `self_top1_drift_r4_to_r6_pct`: fraction of positions where loop-6 top-1 diverges from loop-4 top-1 target
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from .data_prep import INSTR_MATH
from .grading import read_jsonl
from .onpolicy_v3 import annotate_spans
from .ouro_utils import (
    chunked_token_nll_and_top1,
    format_chat_prompt_clean,
    forward_all_loops,
    get_lm_head,
    load_model_and_tokenizer,
)
from .train_sft import spans_to_token_mask


def load_eval_samples_with_questions(eval_dir: Path, qmap: dict[str, str], max_traces: int) -> tuple[list[dict[str, Any]], float]:
    if not eval_dir.exists():
        return [], 0.0
    cands = sorted(eval_dir.glob("math500*.jsonl"))
    if not cands:
        return [], 0.0
    all_rows = read_jsonl(cands[0])
    mean_out_toks = sum(float(r.get("output_tokens", 0)) for r in all_rows) / max(1, len(all_rows))
    out: list[dict[str, Any]] = []
    for r in all_rows[:max_traces]:
        qid = str(r.get("id", ""))
        q = str(r.get("question") or qmap.get(qid, "")).strip()
        resp = str(r.get("response") or r.get("text") or "").strip()
        if q and resp:
            out.append({"id": qid, "question": q, "response": resp})
    return out, mean_out_toks


@torch.no_grad()
def run_span_stratified_audit(model_path: str, traces: list[dict[str, Any]], mean_out_toks: float, extrap_steps: int = 6) -> dict[str, Any]:
    model, tok = load_model_and_tokenizer(model_path, device="cuda", total_ut_steps=extrap_steps)
    model.eval()
    lm_head = get_lm_head(model)

    tot_tok = 0
    low_gain_tok = 0
    drift_4_to_6 = 0
    prog_nll_r1 = 0.0
    prog_nll_r2 = 0.0
    prog_nll_r4 = 0.0
    prog_tok_cnt = 0
    anc_agree_r2_r4 = 0
    anc_tok_cnt = 0

    for row in traces:
        q = row["question"]
        resp = row["response"]
        if not resp.startswith("<think>"):
            resp = "<think>\n" + resp
        p_str = format_chat_prompt_clean(tok, q + "\n\n" + INSTR_MATH)
        if p_str.rstrip().endswith("<think>"):
            p_str = p_str[: p_str.rfind("<think>")]

        p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
        try:
            enc = tok(resp, add_special_tokens=False, return_offsets_mapping=True)
            r_ids = enc["input_ids"]
            p_spans, a_spans = annotate_spans(resp)
            pmask_full = spans_to_token_mask(enc["offset_mapping"], p_spans)
            amask_full = spans_to_token_mask(enc["offset_mapping"], a_spans)
        except Exception:
            continue

        max_ans = max(0, 2560 - len(p_ids))
        r_ids = r_ids[:max_ans]
        pmask = torch.tensor(pmask_full[: len(r_ids)], dtype=torch.bool, device="cuda")
        amask = torch.tensor(amask_full[: len(r_ids)], dtype=torch.bool, device="cuda")
        if len(r_ids) < 16:
            continue

        full_ids = p_ids + r_ids
        inp = torch.tensor([full_ids[:-1]], dtype=torch.long, device="cuda")
        tgt_ans = torch.tensor(r_ids, dtype=torch.long, device="cuda")
        ans_slice = slice(len(p_ids) - 1, len(full_ids) - 1)

        h_list, _ = forward_all_loops(model, inp, use_cache=False)
        nll1, _ = chunked_token_nll_and_top1(lm_head, h_list[0][0, ans_slice], tgt_ans, chunk_size=512)
        nll2, top2 = chunked_token_nll_and_top1(lm_head, h_list[1][0, ans_slice], tgt_ans, chunk_size=512)
        nll4, top4 = chunked_token_nll_and_top1(lm_head, h_list[3][0, ans_slice], tgt_ans, chunk_size=512)
        _, top6 = chunked_token_nll_and_top1(lm_head, h_list[extrap_steps - 1][0, ans_slice], tgt_ans, chunk_size=512)

        n = int(tgt_ans.numel())
        tot_tok += n
        low_gain_tok += int(((nll2 - nll4) < 0.05).sum().item())
        drift_4_to_6 += int((top4 != top6).sum().item())

        if pmask.any():
            prog_nll_r1 += float(nll1[pmask].sum().item())
            prog_nll_r2 += float(nll2[pmask].sum().item())
            prog_nll_r4 += float(nll4[pmask].sum().item())
            prog_tok_cnt += int(pmask.sum().item())
        if amask.any():
            anc_agree_r2_r4 += int((top2[amask] == top4[amask]).sum().item())
            anc_tok_cnt += int(amask.sum().item())

    del model
    torch.cuda.empty_cache()

    low_gain_frac = low_gain_tok / max(1, tot_tok)
    p_r1 = prog_nll_r1 / max(1, prog_tok_cnt)
    p_r2 = prog_nll_r2 / max(1, prog_tok_cnt)
    p_r4 = prog_nll_r4 / max(1, prog_tok_cnt)
    rel_gain_r1_r4 = 100.0 * (p_r1 - p_r4) / max(1e-6, p_r1)

    return {
        "evaluated_tokens": tot_tok,
        "mean_output_tokens": round(mean_out_toks, 1),
        "low_gain_r2_r4_pct": round(100.0 * low_gain_frac, 2),
        "low_gain_tokens_per_problem": round(mean_out_toks * low_gain_frac, 1),
        "prog_math_nll_r1": round(p_r1, 4),
        "prog_math_nll_r2": round(p_r2, 4),
        "prog_math_nll_r4": round(p_r4, 4),
        "prog_rel_loop_gain_r1_to_r4_pct": round(rel_gain_r1_r4, 2),
        "anchor_r2_r4_agree_pct": round(100.0 * anc_agree_r2_r4 / max(1, anc_tok_cnt), 2),
        "self_top1_drift_r4_to_r6_pct": round(100.0 * drift_4_to_6 / max(1, tot_tok), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default="/data/ibu-bi-ai-share-disk/zk/project/loopstride")
    ap.add_argument("--max-traces", type=int, default=120)
    args = ap.parse_args()

    base = Path(args.base_dir)
    ouro14 = "/data/ibu-bi-ai-share-disk/zk/project/ourloop/models/hf/Ouro-1.4B-Thinking"
    ouro26 = "/data/ibu-bi-ai-share-disk/zk/project/ourloop/models/hf/Ouro-2.6B-Thinking"

    qmap = {str(r["id"]): str(r["question"]) for r in read_jsonl(base / "data" / "eval" / "math500.jsonl")}

    candidates = [
        ("base_ouro14b", ouro14, "base_ouro14b_v2_T4"),
        ("cleanfull_ouro14b_v2", str(base / "runs_v2" / "cleanfull_ouro14b_v2"), "cleanfull_ouro14b_v2_T4"),
        ("tokenskip_ouro14b_v2", str(base / "runs_v2" / "tokenskip_ouro14b_v2"), "tokenskip_ouro14b_v2_T4"),
        ("loopstride_v2_14b", str(base / "runs_v2" / "loopstride_v2_14b"), "loopstride_v2_14b_T4"),
        ("loopstride_v3_fixed_14b", str(base / "runs_v2" / "loopstride_v3_fixed_14b"), "loopstride_v3_fixed_14b_T4"),
        ("loopstride_direct_14b", str(base / "runs_v2" / "loopstride_direct_14b"), "loopstride_direct_14b_T4"),
        ("pure_sgpcot_r1_14b", str(base / "runs_v2" / "pure_sgpcot_r1_14b"), "pure_sgpcot_r1_14b_T4"),
        ("sgpcot_r1_14b", str(base / "runs_v2" / "sgpcot_r1_14b"), "sgpcot_r1_14b_T4"),
        ("loopdiff_direct_14b", str(base / "runs_v2" / "loopdiff_direct_14b"), "loopdiff_direct_14b_T4"),
        ("sgp_delta1_direct_14b", str(base / "runs_v2" / "sgp_delta1_direct_14b"), "sgp_delta1_direct_14b_T4"),
        ("base_ouro26b", ouro26, "base_ouro26b_v2_T4"),
        ("cleanfull_ouro26b_matched", str(base / "runs_v2" / "cleanfull_ouro26b_matched"), "cleanfull_ouro26b_matched_T4"),
        ("loopstride_ouro26b_matched", str(base / "runs_v2" / "loopstride_ouro26b_matched"), "loopstride_ouro26b_matched_T4"),
        ("loopstride_v2_26b", str(base / "runs_v2" / "loopstride_v2_26b"), "loopstride_v2_26b_T4"),
    ]

    rep_dir = base / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    for tag, mpath, eval_sub in candidates:
        if not Path(mpath).exists():
            continue
        own_traces, mean_tok = load_eval_samples_with_questions(base / "evals_v2" / eval_sub, qmap, args.max_traces)
        if not own_traces:
            continue
        print(f"[post_probe_v2] span-stratified audit on {tag} ({len(own_traces)} traces, mean_tok={mean_tok:.1f})...", flush=True)
        results[tag] = run_span_stratified_audit(mpath, own_traces, mean_tok, extrap_steps=6)

    (rep_dir / "POST_PROBE_SPAN_REPORT.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    lines = [
        "# LoopStride Span-Stratified Mechanistic Probe (Figure 4)\n",
        "| Model | Mean Toks | Low-Gain Toks/Prob (`Δ2→4 < 0.05`) | Math `prog` NLL (`r1→r4`) | Math Rel Gain (`r1→r4`) | Anchor `r2==r4` | Top-1 Drift (`r4≠r6`) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for tag, d in results.items():
        lines.append(
            f"| `{tag}` | {d['mean_output_tokens']} | **{d['low_gain_tokens_per_problem']}** ({d['low_gain_r2_r4_pct']}%) | "
            f"`{d['prog_math_nll_r1']} → {d['prog_math_nll_r4']}` | **{d['prog_rel_loop_gain_r1_to_r4_pct']}%** | "
            f"{d['anchor_r2_r4_agree_pct']}% | **{d['self_top1_drift_r4_to_r6_pct']}%** |"
        )
    md_path = rep_dir / "POST_PROBE_SPAN_REPORT.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
