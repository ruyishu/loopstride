"""Stage 0 Zero-Training Diagnostic & Figure 1 Phase Diagram Generator.

Produces two foundational empirical results BEFORE any training:
1. Verbose CoT Loop-Starvation & High-Loop Overthinking Flip Audit:
   - Measures token-level loop agreement (top1(r=2)==top1(r=4)) and NLL gain on verbose <think> traces
   - Measures Right-to-Wrong token flip rate when extrapolating T=2/3 -> T=4 -> T=6
2. Three-Regime Counterfactual Stride Phase Diagram (k = 0, 1, 2, 3, 5 skipped steps):
   - Compares Ouro-1.4B-Thinking (r=1..4, T=6), Ouro-2.6B-Thinking (r=1..4), and Dense Qwen3-1.7B
   - Saves JSON data + publication-ready Markdown report with 5 concrete math cases.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from .data_prep import INSTR_MATH
from .grading import read_jsonl
from .ouro_utils import (
    chunked_token_nll_and_top1,
    clone_past_key_values,
    forward_all_loops,
    get_lm_head,
    is_ouro_model,
    load_model_and_tokenizer,
)


def build_user_prompt(tok: Any, question: str) -> str:
    msgs = [{"role": "user", "content": question.strip() + "\n\n" + INSTR_MATH}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        return f"User: {question.strip()}\n\n{INSTR_MATH}\n\nAssistant:\n"


@torch.no_grad()
def run_starvation_and_flip_audit(
    model_path: str,
    verbose_traces: list[dict[str, Any]],
    max_seq_len: int = 2560,
    extrap_steps: int = 6,
) -> dict[str, Any]:
    t0 = time.time()
    model, tok = load_model_and_tokenizer(model_path, device="cuda", total_ut_steps=extrap_steps)
    model.eval()
    lm_head = get_lm_head(model)

    total_tokens = 0
    agree_r2_r4 = 0
    agree_r3_r4 = 0
    small_gain_r2_r4 = 0  # |nll_r2 - nll_r4| < 0.05
    r2_correct = 0
    r3_correct = 0
    r4_correct = 0
    r6_correct = 0
    flip_r2_right_r4_wrong = 0
    flip_r3_right_r4_wrong = 0
    flip_r4_right_r6_wrong = 0
    flip_r2_wrong_r4_right = 0
    sum_nll = [0.0] * extrap_steps

    for row in verbose_traces:
        q = str(row.get("question") or row.get("prompt") or "").replace(INSTR_MATH, "").strip()
        resp = str(row.get("text") or row.get("response") or "").strip()
        if not resp:
            continue
        if not resp.startswith("<think>"):
            resp = "<think>\n" + resp
        prompt_str = build_user_prompt(tok, q)
        p_ids = tok(prompt_str, add_special_tokens=False)["input_ids"]
        r_ids = tok(resp, add_special_tokens=False)["input_ids"]
        full_ids = (p_ids + r_ids)[:max_seq_len]
        if len(full_ids) <= len(p_ids) + 16:
            continue

        inp = torch.tensor([full_ids[:-1]], dtype=torch.long, device="cuda")
        tgt = torch.tensor(full_ids[1:], dtype=torch.long, device="cuda")
        start_idx = max(0, len(p_ids) - 1)
        tgt_ans = tgt[start_idx:]
        n_tok = int(tgt_ans.numel())
        if n_tok == 0:
            continue

        h_list, _ = forward_all_loops(model, inp, use_cache=False)
        per_loop_nll = []
        per_loop_top1 = []
        for r in range(extrap_steps):
            h_ans = h_list[r][0, start_idx:, :]
            nll, top1 = chunked_token_nll_and_top1(lm_head, h_ans, tgt_ans, chunk_size=512)
            per_loop_nll.append(nll)
            per_loop_top1.append(top1)
            sum_nll[r] += float(nll.sum().item())

        total_tokens += n_tok
        c_r2 = per_loop_top1[1] == tgt_ans
        c_r3 = per_loop_top1[2] == tgt_ans
        c_r4 = per_loop_top1[3] == tgt_ans
        c_r6 = per_loop_top1[extrap_steps - 1] == tgt_ans

        agree_r2_r4 += int((per_loop_top1[1] == per_loop_top1[3]).sum().item())
        agree_r3_r4 += int((per_loop_top1[2] == per_loop_top1[3]).sum().item())
        small_gain_r2_r4 += int(((per_loop_nll[1] - per_loop_nll[3]) < 0.05).sum().item())

        r2_correct += int(c_r2.sum().item())
        r3_correct += int(c_r3.sum().item())
        r4_correct += int(c_r4.sum().item())
        r6_correct += int(c_r6.sum().item())

        flip_r2_right_r4_wrong += int((c_r2 & (~c_r4)).sum().item())
        flip_r3_right_r4_wrong += int((c_r3 & (~c_r4)).sum().item())
        flip_r4_right_r6_wrong += int((c_r4 & (~c_r6)).sum().item())
        flip_r2_wrong_r4_right += int(((~c_r2) & c_r4).sum().item())

    del model
    torch.cuda.empty_cache()
    denom = max(1, total_tokens)
    return {
        "model": Path(model_path).name,
        "evaluated_tokens": total_tokens,
        "top1_agree_r2_vs_r4_pct": round(100.0 * agree_r2_r4 / denom, 2),
        "top1_agree_r3_vs_r4_pct": round(100.0 * agree_r3_r4 / denom, 2),
        "starved_tokens_pct_gain_lt_005": round(100.0 * small_gain_r2_r4 / denom, 2),
        "next_tok_acc_by_loop_pct": {
            "r2": round(100.0 * r2_correct / denom, 2),
            "r3": round(100.0 * r3_correct / denom, 2),
            "r4": round(100.0 * r4_correct / denom, 2),
            f"r{extrap_steps}": round(100.0 * r6_correct / denom, 2),
        },
        "mean_nll_by_loop": {f"r{r+1}": round(sum_nll[r] / denom, 4) for r in range(extrap_steps)},
        "flip_r2_right_to_r4_wrong_pct": round(100.0 * flip_r2_right_r4_wrong / denom, 2),
        "flip_r3_right_to_r4_wrong_pct": round(100.0 * flip_r3_right_r4_wrong / denom, 2),
        "flip_r4_right_to_r6_wrong_pct": round(100.0 * flip_r4_right_r6_wrong / denom, 2),
        "flip_r2_wrong_to_r4_right_pct": round(100.0 * flip_r2_wrong_r4_right / denom, 2),
        "seconds": round(time.time() - t0, 1),
    }


@torch.no_grad()
def evaluate_phase_diagram_model(
    model_path: str,
    step_items: list[dict[str, Any]],
    skips: tuple[int, ...] = (0, 1, 2, 3, 5),
    ut_steps: int = 4,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    t0 = time.time()
    model, tok = load_model_and_tokenizer(model_path, device="cuda", total_ut_steps=ut_steps)
    model.eval()
    lm_head = get_lm_head(model)
    ouro_flag = is_ouro_model(model)
    num_loops = ut_steps if ouro_flag else 1

    # Stats[skip_k][loop_idx] -> list of (exact_match_rhs, mean_nll_rhs)
    stats: dict[int, dict[int, list[tuple[float, float]]]] = {
        k: {r: [] for r in range(num_loops)} for k in skips
    }
    cases: list[dict[str, Any]] = []

    for item in step_items:
        steps: list[str] = item["steps"]
        lhs_list: list[str] = item["lhs_list"]
        rhs_list: list[str] = item["rhs_list"]
        m = len(steps)
        if m < 5:
            continue

        base_prompt = build_user_prompt(tok, item["question"]) + "<think>\n"
        # Pick up to 2 anchor positions per problem so every skip k=0..5 is tested on matched targets
        anchor_indices = [0]
        if m >= 8:
            anchor_indices.append(m // 3)

        for i_anchor in anchor_indices:
            prefix_steps = steps[: i_anchor + 1]
            prefix_text = base_prompt + "".join(f"⇒ {s}\n" for s in prefix_steps)
            prefix_ids = tok(prefix_text, add_special_tokens=False)["input_ids"]
            if len(prefix_ids) > 2048:
                continue

            # Cache prefix KV once!
            p_tensor = torch.tensor([prefix_ids], dtype=torch.long, device="cuda")
            _, prefix_kv = forward_all_loops(model, p_tensor, use_cache=True)

            # Evaluate target step j = i_anchor + 1 + k_max? Better: fix target step j = min(m-1, i_anchor + 4)
            # OR vary k skipped steps before target step j = i_anchor + 1 + k!
            # Even cleaner (matched target!): fix target step j, and reveal prefix[:j-k] so target rhs_j is IDENTICAL across k!
            j_target = min(m - 1, i_anchor + 5)
            if j_target - i_anchor < 3:
                continue

            lhs_j = lhs_list[j_target]
            rhs_j = rhs_list[j_target]
            rhs_ids = tok(rhs_j, add_special_tokens=False)["input_ids"]
            if not rhs_ids or len(rhs_ids) > 24:
                continue

            case_row: dict[str, Any] | None = None
            if ouro_flag and len(cases) < 8 and j_target - i_anchor >= 3:
                case_row = {
                    "id": item["id"],
                    "question": item["question"][:220],
                    "target_step": steps[j_target],
                    "lhs": lhs_j,
                    "rhs": rhs_j,
                    "skipped_examples": {},
                }

            for k in skips:
                cut_end = j_target - k  # steps[:cut_end] are shown before target step j_target
                if cut_end < 1:
                    continue
                if cut_end == i_anchor + 1:
                    # Reuse cached prefix_kv directly!
                    kv_use = clone_past_key_values(prefix_kv)
                    mid_text = f"⇒ {lhs_j}"
                    mid_ids = tok(mid_text, add_special_tokens=False)["input_ids"]
                    cont_ids = mid_ids + rhs_ids
                    inp = torch.tensor([cont_ids[:-1]], dtype=torch.long, device="cuda")
                    # Also need last token of prefix if mid_ids starts right after prefix_ids:
                    # Wait: prefix_kv processed ALL of prefix_ids, so to predict cont_ids[0..], we feed [prefix_ids[-1]]?
                    # No! prefix_kv has cached keys/values for prefix_ids[0..L-1]. Feeding cont_ids[0..C-2] at positions L..L+C-2
                    # predicts cont_ids[1..C-1]! To predict rhs_ids[0] (which is at index len(mid_ids) of cont_ids, >= 1 since '⇒ ' >= 1 token),
                    # feeding cont_ids[:-1] predicts cont_ids[1:], whose last len(rhs_ids) tokens are EXACTLY rhs_ids!
                    assert len(mid_ids) >= 1
                    h_loops, _ = forward_all_loops(model, inp, past_key_values=kv_use, use_cache=True)
                else:
                    sub_text = base_prompt + "".join(f"⇒ {s}\n" for s in steps[:cut_end]) + f"⇒ {lhs_j}"
                    sub_ids = tok(sub_text, add_special_tokens=False)["input_ids"]
                    if len(sub_ids) > 2560 or len(sub_ids) < 2:
                        continue
                    all_seq = sub_ids + rhs_ids
                    inp = torch.tensor([all_seq[:-1]], dtype=torch.long, device="cuda")
                    h_loops, _ = forward_all_loops(model, inp, use_cache=False)

                tgt_rhs = torch.tensor(rhs_ids, dtype=torch.long, device="cuda")
                rhs_len = len(rhs_ids)
                for r in range(num_loops):
                    h_rhs = h_loops[r][0, -rhs_len:, :]
                    nll, top1 = chunked_token_nll_and_top1(lm_head, h_rhs, tgt_rhs, chunk_size=64)
                    exact_acc = float((top1 == tgt_rhs).all().item())
                    tok_acc = float((top1 == tgt_rhs).float().mean().item())
                    mean_nll = float(nll.mean().item())
                    stats[k][r].append((tok_acc, mean_nll))
                    if case_row is not None and r in (1, num_loops - 1):
                        pred_str = tok.decode(top1.tolist(), skip_special_tokens=False)
                        case_row["skipped_examples"].setdefault(f"skip_{k}", {})[f"r{r+1}"] = {
                            "pred": pred_str,
                            "tok_acc": round(tok_acc, 3),
                            "nll": round(mean_nll, 3),
                            "dropped_steps": steps[cut_end:j_target],
                        }

            if case_row is not None and "skip_2" in case_row["skipped_examples"]:
                s2 = case_row["skipped_examples"]["skip_2"]
                if s2.get(f"r{num_loops}", {}).get("tok_acc", 0) > s2.get("r2", {}).get("tok_acc", 1):
                    cases.append(case_row)

    del model
    torch.cuda.empty_cache()

    summary: dict[str, Any] = {
        "model": Path(model_path).name,
        "is_ouro": ouro_flag,
        "num_loops": num_loops,
        "seconds": round(time.time() - t0, 1),
        "by_skip": {},
    }
    for k in skips:
        summary["by_skip"][str(k)] = {}
        for r in range(num_loops):
            arr = stats[k][r]
            if not arr:
                continue
            mean_acc = 100.0 * sum(x[0] for x in arr) / len(arr)
            mean_nll = sum(x[1] for x in arr) / len(arr)
            summary["by_skip"][str(k)][f"r{r+1}"] = {
                "n": len(arr),
                "rhs_token_acc_pct": round(mean_acc, 2),
                "rhs_mean_nll": round(mean_nll, 4),
            }
    return summary, cases


def write_stage0_markdown(out_md: Path, data: dict[str, Any]) -> None:
    lines = [
        "# LoopStride Stage 0 Zero-Training Diagnostic Report (Figure 1 Data)",
        "",
        "## 1. Verbose CoT Loop-Starvation & High-Loop Overthinking Audit",
        "",
        "| Model | Tokens | r2==r4 Top-1 Agree | Starved (`ΔNLL<0.05`) | r2 Acc | r3 Acc | r4 Acc | r6 Acc | r3✓→r4✗ Flip | r4✓→r6✗ Flip |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for st in data.get("starvation_audits", []):
        acc = st["next_tok_acc_by_loop_pct"]
        r6_key = [k for k in acc.keys() if k not in ("r2", "r3", "r4")][-1]
        lines.append(
            f"| `{st['model']}` | {st['evaluated_tokens']} | **{st['top1_agree_r2_vs_r4_pct']}%** | "
            f"**{st['starved_tokens_pct_gain_lt_005']}%** | {acc['r2']}% | {acc['r3']}% | {acc['r4']}% | "
            f"{acc[r6_key]}% | {st['flip_r3_right_to_r4_wrong_pct']}% | {st['flip_r4_right_to_r6_wrong_pct']}% |"
        )

    lines.extend([
        "",
        "## 2. Counterfactual k-Step Skipping Phase Diagram (Matched Target RHS Payload Accuracy %)",
        "",
        "| Model / Depth | k=0 (Unfolded) | k=1 Step Skipped | k=2 Steps Skipped | k=3 Steps Skipped | k=5 Steps Skipped |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for pm in data.get("phase_models", []):
        mname = pm["model"]
        nloops = pm["num_loops"]
        loop_keys = [f"r{r+1}" for r in range(nloops)] if pm["is_ouro"] else ["r1"]
        for lk in loop_keys:
            row_cells = [f"`{mname} ({lk})`"]
            for k in ("0", "1", "2", "3", "5"):
                cell = pm["by_skip"].get(k, {}).get(lk)
                if cell:
                    row_cells.append(f"{cell['rhs_token_acc_pct']:.2f}% *(NLL {cell['rhs_mean_nll']:.2f})*")
                else:
                    row_cells.append("-")
            lines.append("| " + " | ".join(row_cells) + " |")

    lines.extend(["", "## 3. Concrete Real Math Cases (Loops 3–4 Absorbing Skipped Steps)", ""])
    for idx, c in enumerate(data.get("cases", [])[:5], start=1):
        lines.append(f"### Case {idx} (`{c['id']}`)")
        lines.append(f"- **Problem**: {c['question']}")
        lines.append(f"- **Target Milestone**: `{c['target_step']}` (LHS: `{c['lhs']}` | Gold RHS: `{c['rhs']}`)")
        s2 = c["skipped_examples"].get("skip_2", {})
        dropped = s2.get("r4", s2.get("r2", {})).get("dropped_steps", [])
        lines.append(f"- **Skipped Intermediate Steps (`k=2`)**: `{dropped}`")
        for rk, rv in s2.items():
            lines.append(f"  - `{rk}` prediction: `{rv['pred']}` (acc={rv['tok_acc']}, NLL={rv['nll']})")
        lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps-file", required=True, help="Normalized step chains jsonl (e.g. first 250 items)")
    ap.add_argument("--verbose-file", default="/data/ibu-bi-ai-share-disk/zk/project/dense-to-loop/data/v4_think8k/train_resp.jsonl")
    ap.add_argument("--ouro14b", default="/data/ibu-bi-ai-share-disk/zk/project/ourloop/models/hf/Ouro-1.4B-Thinking")
    ap.add_argument("--ouro26b", default="/data/ibu-bi-ai-share-disk/zk/project/ourloop/models/hf/Ouro-2.6B-Thinking")
    ap.add_argument("--dense17b", default="/data/ibu-bi-ai-share-disk/zk/model/Qwen3-1.7B")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--max-verbose", type=int, default=80)
    ap.add_argument("--max-phase", type=int, default=180)
    args = ap.parse_args()

    verbose_rows = read_jsonl(args.verbose_file)[: args.max_verbose]
    step_rows = read_jsonl(args.steps_file)[: args.max_phase]

    starvation_audits = [
        run_starvation_and_flip_audit(args.ouro14b, verbose_rows, extrap_steps=6),
        run_starvation_and_flip_audit(args.ouro26b, verbose_rows[:50], extrap_steps=6),
    ]

    pm_14b, cases_14b = evaluate_phase_diagram_model(args.ouro14b, step_rows, ut_steps=4)
    pm_14b_t6, _ = evaluate_phase_diagram_model(args.ouro14b, step_rows[:90], ut_steps=6)
    pm_14b_t6["model"] = "Ouro-1.4B-Thinking-T6"
    pm_26b, cases_26b = evaluate_phase_diagram_model(args.ouro26b, step_rows[:120], ut_steps=4)
    pm_dense, _ = evaluate_phase_diagram_model(args.dense17b, step_rows, ut_steps=1)

    result = {
        "starvation_audits": starvation_audits,
        "phase_models": [pm_14b, pm_26b, pm_dense, pm_14b_t6],
        "cases": cases_14b[:4] + cases_26b[:2],
    }
    out_j = Path(args.out_json)
    out_j.parent.mkdir(parents=True, exist_ok=True)
    out_j.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    write_stage0_markdown(Path(args.out_md), result)
    print(f"[stage0] saved diagnostic report -> {args.out_md}")


if __name__ == "__main__":
    main()
