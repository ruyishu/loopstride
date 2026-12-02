"""Module 2: Counterfactual Loop-Stride Compiler (Incremental KV-Cache Branching).

Measures Ouro's own 4-loop jump capacity on normalized step chains [s_1, ..., s_M]:
- Folds intermediate micro-steps whenever full-depth NLL_r4(rhs | jumped) - NLL_r4(rhs | full) <= tau
- Retains explicit KV milestones whenever NLL_r4 spikes above tau
- Annotates exact character spans for:
    * prog_char_spans (a_t = 1): jumped RHS payloads where recurrent loops do multi-step work
    * anchor_char_spans (a_t = 0): scaffold & already-converged tokens where loops 3-4 must stay anchored
- Simultaneously emits matched ablation datasets:
    * loopstride_tau035 (Main), loopstride_tau015 (Conservative), loopstride_tau070 (Aggressive)
    * clean_full (Stride=1, 0 steps skipped)
    * overfold_d4 (Fixed stride=4 ignoring milestone guard)
    * tokenskip_matched (Perplexity low-NLL token pruning matched to loopstride compression ratio)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from .data_prep import INSTR_MATH
from .grading import read_jsonl, write_jsonl
from .ouro_utils import (
    chunked_token_nll_and_top1,
    clone_past_key_values,
    forward_all_loops,
    get_lm_head,
    load_model_and_tokenizer,
)


def build_user_prompt(tok: Any, question: str) -> str:
    msgs = [{"role": "user", "content": question.strip() + "\n\n" + INSTR_MATH}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        return f"User: {question.strip()}\n\n{INSTR_MATH}\n\nAssistant:\n"


def render_milestone_response(
    selected_indices: list[int],
    steps: list[str],
    lhs_list: list[str],
    rhs_list: list[str],
    strides: list[int],
    nll_r2_list: list[float],
    nll_r4_list: list[float],
    final_boxed: str,
) -> dict[str, Any]:
    """Build assistant response string + exact character spans for prog_mask (a_t=1) and anchor_mask (a_t=0)."""
    parts = ["<think>\n"]
    cursor = len(parts[0])
    prog_char_spans: list[list[int]] = []
    anchor_char_spans: list[list[int]] = []

    for idx_pos, step_idx in enumerate(selected_indices):
        lhs = lhs_list[step_idx]
        rhs = rhs_list[step_idx]
        stride = strides[idx_pos]
        gain_2_to_4 = nll_r2_list[idx_pos] - nll_r4_list[idx_pos]

        prefix_conn = "⇒ " + lhs
        conn_start = cursor
        conn_end = conn_start + len(prefix_conn)
        anchor_char_spans.append([conn_start, conn_end])
        parts.append(prefix_conn)
        cursor = conn_end

        rhs_start = cursor
        rhs_end = rhs_start + len(rhs)
        if stride >= 2 or gain_2_to_4 >= 0.15:
            prog_char_spans.append([rhs_start, rhs_end])
        else:
            anchor_char_spans.append([rhs_start, rhs_end])
        parts.append(rhs + "\n")
        cursor = rhs_end + 1

    tail_prefix = "</think>\nFinal Answer: \\boxed{"
    tp_start = cursor
    tp_end = tp_start + len(tail_prefix)
    anchor_char_spans.append([tp_start, tp_end])
    parts.append(tail_prefix)
    cursor = tp_end

    ans_str = str(final_boxed)
    ans_start = cursor
    ans_end = ans_start + len(ans_str)
    # Final boxed answer benefits from full loop verification if last step was folded or multi-step
    prog_char_spans.append([ans_start, ans_end])
    parts.append(ans_str + "}")
    cursor = ans_end + 1

    assistant_text = "".join(parts)
    return {
        "assistant_text": assistant_text,
        "kept_steps": len(selected_indices),
        "orig_steps": len(steps),
        "prog_char_spans": prog_char_spans,
        "anchor_char_spans": anchor_char_spans,
    }


@torch.no_grad()
def compile_single_item(
    model: torch.nn.Module,
    lm_head: torch.nn.Module,
    tok: Any,
    item: dict[str, Any],
    taus: tuple[float, ...] = (0.35, 0.15, 0.70),
    max_stride: int = 4,
) -> dict[str, dict[str, Any]] | None:
    steps: list[str] = item["steps"]
    lhs_list: list[str] = item["lhs_list"]
    rhs_list: list[str] = item["rhs_list"]
    final_boxed: str = str(item.get("final_boxed") or item["answer"])
    m = len(steps)
    if m < 2:
        return None

    user_prompt = build_user_prompt(tok, item["question"]) + "<think>\n"
    prompt_ids = tok(user_prompt, add_special_tokens=False)["input_ids"]
    if len(prompt_ids) > 2048:
        return None

    # 1. Single full teacher-forced pass to obtain baseline NLL_full_r4 and token-level NLL for TokenSkip
    step_tok_spans: list[tuple[int, int, int]] = []  # (step_start_tok, rhs_start_tok, rhs_end_tok)
    seq_ids = list(prompt_ids)
    for j in range(m):
        s_start = len(seq_ids)
        lhs_ids = tok("⇒ " + lhs_list[j], add_special_tokens=False)["input_ids"]
        rhs_ids = tok(rhs_list[j], add_special_tokens=False)["input_ids"]
        nl_ids = tok("\n", add_special_tokens=False)["input_ids"]
        if not rhs_ids:
            rhs_ids = lhs_ids[-1:]
            lhs_ids = lhs_ids[:-1]
        seq_ids.extend(lhs_ids)
        r_start = len(seq_ids)
        seq_ids.extend(rhs_ids)
        r_end = len(seq_ids)
        seq_ids.extend(nl_ids)
        step_tok_spans.append((s_start, r_start, r_end))

    if len(seq_ids) > 3584:
        return None

    inp_full = torch.tensor([seq_ids[:-1]], dtype=torch.long, device="cuda")
    tgt_full = torch.tensor(seq_ids[1:], dtype=torch.long, device="cuda")
    h_full_loops, _ = forward_all_loops(model, inp_full, use_cache=False)

    ans_start = max(0, len(prompt_ids) - 1)
    nll_full_r2, _ = chunked_token_nll_and_top1(lm_head, h_full_loops[1][0, ans_start:], tgt_full[ans_start:])
    nll_full_r4, top1_full_r4 = chunked_token_nll_and_top1(lm_head, h_full_loops[-1][0, ans_start:], tgt_full[ans_start:])

    base_rhs_nll_r4: list[float] = []
    base_rhs_nll_r2: list[float] = []
    for j in range(m):
        _, r_s, r_e = step_tok_spans[j]
        # Token at seq_ids[idx] is predicted at tgt_full[idx - 1], which is offset (idx - 1 - ans_start)
        rel_s = max(0, (r_s - 1) - ans_start)
        rel_e = max(rel_s + 1, (r_e - 1) - ans_start)
        base_rhs_nll_r4.append(float(nll_full_r4[rel_s:rel_e].mean().item()))
        base_rhs_nll_r2.append(float(nll_full_r2[rel_s:rel_e].mean().item()))

    # 2. Greedy incremental KV-cache stride compiler for primary tau (taus[0] = 0.35),
    #    while also recording jump deltas to derive secondary taus cleanly!
    def run_stride_dp_with_kv(tau_val: float) -> dict[str, Any]:
        p_tensor = torch.tensor([prompt_ids], dtype=torch.long, device="cuda")
        _, cur_kv = forward_all_loops(model, p_tensor, use_cache=True)
        cur_idx = -1
        sel_indices: list[int] = []
        sel_strides: list[int] = []
        sel_nll2: list[float] = []
        sel_nll4: list[float] = []

        while cur_idx < m - 1:
            rem = (m - 1) - cur_idx
            max_d = min(max_stride, rem)
            chosen_d = 1
            chosen_nll2 = base_rhs_nll_r2[cur_idx + 1]
            chosen_nll4 = base_rhs_nll_r4[cur_idx + 1]

            # Test candidate strides from largest d down to 2
            for d in range(max_d, 1, -1):
                cand_j = cur_idx + d
                lhs_ids = tok("⇒ " + lhs_list[cand_j], add_special_tokens=False)["input_ids"]
                rhs_ids = tok(rhs_list[cand_j], add_special_tokens=False)["input_ids"]
                if not rhs_ids or not lhs_ids:
                    continue
                cand_seq = lhs_ids + rhs_ids
                kv_try = clone_past_key_values(cur_kv)
                inp_try = torch.tensor([cand_seq[:-1]], dtype=torch.long, device="cuda")
                tgt_rhs = torch.tensor(rhs_ids, dtype=torch.long, device="cuda")
                h_try, _ = forward_all_loops(model, inp_try, past_key_values=kv_try, use_cache=True)

                rlen = len(rhs_ids)
                nll4, top1_4 = chunked_token_nll_and_top1(lm_head, h_try[-1][0, -rlen:], tgt_rhs, chunk_size=64)
                mean_nll4 = float(nll4.mean().item())
                delta4 = mean_nll4 - base_rhs_nll_r4[cand_j]
                exact4 = bool((top1_4 == tgt_rhs).all().item())

                if delta4 <= tau_val or (exact4 and delta4 <= tau_val * 1.8):
                    nll2, _ = chunked_token_nll_and_top1(lm_head, h_try[1][0, -rlen:], tgt_rhs, chunk_size=64)
                    chosen_d = d
                    chosen_nll4 = mean_nll4
                    chosen_nll2 = float(nll2.mean().item())
                    break

            next_j = cur_idx + chosen_d
            sel_indices.append(next_j)
            sel_strides.append(chosen_d)
            sel_nll2.append(chosen_nll2)
            sel_nll4.append(chosen_nll4)

            # Advance cur_kv by appending the committed milestone step `⇒ steps[next_j]\n`
            step_commit_ids = tok(f"⇒ {steps[next_j]}\n", add_special_tokens=False)["input_ids"]
            inp_commit = torch.tensor([step_commit_ids], dtype=torch.long, device="cuda")
            _, cur_kv = forward_all_loops(model, inp_commit, past_key_values=cur_kv, use_cache=True)
            cur_idx = next_j

        return render_milestone_response(
            sel_indices, steps, lhs_list, rhs_list, sel_strides, sel_nll2, sel_nll4, final_boxed
        )

    out_variants: dict[str, dict[str, Any]] = {}
    for tau_v in taus:
        key = f"tau{int(round(tau_v * 100)):03d}"
        res = run_stride_dp_with_kv(tau_v)
        out_variants[key] = {
            "id": item["id"],
            "question": item["question"],
            "answer": item["answer"],
            **res,
        }

    # 3. Clean Full Steps (Stride = 1 everywhere, 0 steps skipped)
    full_indices = list(range(m))
    res_full = render_milestone_response(
        full_indices, steps, lhs_list, rhs_list, [1] * m, base_rhs_nll_r2, base_rhs_nll_r4, final_boxed
    )
    out_variants["clean_full"] = {
        "id": item["id"],
        "question": item["question"],
        "answer": item["answer"],
        **res_full,
    }

    # 4. OverFold (Blind fixed stride = 4 ignoring milestone guard, always keeping final step m-1)
    over_indices = list(range(3, m - 1, 4)) + [m - 1]
    over_strides = [over_indices[0] + 1] + [over_indices[k] - over_indices[k - 1] for k in range(1, len(over_indices))]
    res_over = render_milestone_response(
        over_indices,
        steps,
        lhs_list,
        rhs_list,
        over_strides,
        [base_rhs_nll_r2[idx] for idx in over_indices],
        [base_rhs_nll_r4[idx] for idx in over_indices],
        final_boxed,
    )
    out_variants["overfold_d4"] = {
        "id": item["id"],
        "question": item["question"],
        "answer": item["answer"],
        **res_over,
    }

    # 5. TokenSkip Matched Baseline: keep top-NLL tokens inside <think> matching tau035's compression ratio!
    main_res = out_variants[f"tau{int(round(taus[0] * 100)):03d}"]
    keep_ratio = max(0.20, min(0.85, len(main_res["assistant_text"]) / max(1, len(res_full["assistant_text"]))))
    body_tok_ids = seq_ids[len(prompt_ids):]
    body_nlls = nll_full_r4[: len(body_tok_ids)].tolist()
    if len(body_tok_ids) > 8:
        sorted_nlls = sorted(body_nlls, reverse=True)
        cutoff = sorted_nlls[min(len(sorted_nlls) - 1, max(1, int(len(sorted_nlls) * keep_ratio)))]
        nl_set = set(tok("\n", add_special_tokens=False)["input_ids"])
        pruned_ids = [
            tid for tid, nv in zip(body_tok_ids, body_nlls) if (nv >= cutoff or tid in nl_set)
        ]
        pruned_body = tok.decode(pruned_ids, skip_special_tokens=False).strip()
    else:
        pruned_body = "\n".join(f"⇒ {s}" for s in steps)
    tskip_text = f"<think>\n{pruned_body}\n</think>\nFinal Answer: \\boxed{{{final_boxed}}}"
    out_variants["tokenskip_matched"] = {
        "id": item["id"],
        "question": item["question"],
        "answer": item["answer"],
        "assistant_text": tskip_text,
        "kept_steps": m,
        "orig_steps": m,
        "prog_char_spans": [],
        "anchor_char_spans": [],
    }

    return out_variants


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Normalized steps jsonl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="/data/ibu-bi-ai-share-disk/zk/project/ourloop/models/hf/Ouro-1.4B-Thinking")
    ap.add_argument("--taus", default="0.35,0.15,0.70")
    ap.add_argument("--max-stride", type=int, default=4)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-id", type=int, default=0)
    args = ap.parse_args()

    taus = tuple(float(x) for x in args.taus.split(",") if x.strip())
    rows = read_jsonl(args.input)
    shard_rows = [r for i, r in enumerate(rows) if i % args.num_shards == args.shard_id]
    print(f"[stride_compiler shard {args.shard_id}/{args.num_shards}] compiling {len(shard_rows)} items with {Path(args.model).name}")

    t0 = time.time()
    model, tok = load_model_and_tokenizer(args.model, device="cuda", total_ut_steps=4)
    model.eval()
    lm_head = get_lm_head(model)

    buckets: dict[str, list[dict[str, Any]]] = {}
    for idx, item in enumerate(shard_rows):
        res = compile_single_item(model, lm_head, tok, item, taus=taus, max_stride=args.max_stride)
        if res is None:
            continue
        for k, v in res.items():
            buckets.setdefault(k, []).append(v)
        if (idx + 1) % 200 == 0:
            main_k = f"tau{int(round(taus[0] * 100)):03d}"
            avg_k = sum(x["kept_steps"] for x in buckets[main_k]) / max(1, len(buckets[main_k]))
            avg_o = sum(x["orig_steps"] for x in buckets[main_k]) / max(1, len(buckets[main_k]))
            print(
                f"  [shard {args.shard_id}] {idx+1}/{len(shard_rows)} ({time.time()-t0:.1f}s) "
                f"steps: {avg_o:.1f} -> {avg_k:.1f} ({100.0*avg_k/max(1.0, avg_o):.1f}%)",
                flush=True,
            )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f".shard{args.shard_id}.jsonl" if args.num_shards > 1 else ".jsonl"
    stats_summary: dict[str, Any] = {}
    for k, arr in buckets.items():
        write_jsonl(out_dir / f"{k}{suffix}", arr)
        avg_chars = sum(len(x["assistant_text"]) for x in arr) / max(1, len(arr))
        avg_kept = sum(x["kept_steps"] for x in arr) / max(1, len(arr))
        avg_orig = sum(x["orig_steps"] for x in arr) / max(1, len(arr))
        stats_summary[k] = {
            "count": len(arr),
            "avg_chars": round(avg_chars, 1),
            "avg_kept_steps": round(avg_kept, 2),
            "avg_orig_steps": round(avg_orig, 2),
            "step_retention_pct": round(100.0 * avg_kept / max(0.01, avg_orig), 2),
        }

    (out_dir / f"compile_stats_shard{args.shard_id}.json").write_text(
        json.dumps(stats_summary, indent=2), encoding="utf-8"
    )
    print(f"[stride_compiler shard {args.shard_id}] finished in {time.time()-t0:.1f}s: {json.dumps(stats_summary)}")


if __name__ == "__main__":
    main()
