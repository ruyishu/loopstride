"""LoopStride-v3 On-Policy Fixed-Loop Brevity Rollout + Hybrid Stride-DPO Dataset Builder.

Two modes:
1. --mode rollout: Runs vLLM G=4 batched T=4 sampling from LoopStride-v2-1.4B on stratified math prompts
   (GSM8K + MATH + OpenR1, strictly decontaminated), verifies answers, selects:
   - chosen (y+): shortest verified-correct T=4 trajectory (with light hesitation-fluff pruning)
   - rejected (y-): longest verified-correct rollout (if >=1.40x longer) or longest wrong/truncated rollout
2. --mode merge: Merges on-policy rollout shards (upsampled 2x) with matched counterfactual mid-stride pairs
   constructed from compiled_v2_14b ({overfold_v2 milestones + interleaved loopstride_v2} vs clean_full_v2),
   attaching exact prog_char_spans and anchor_char_spans for LoopStride multi-loop training.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Any

from .data_prep import INSTR_MATH, _norm_q
from .grading import extract_last_boxed, read_jsonl, verify_math_answer, write_jsonl
from .stride_compiler_v2 import FLUFF_RE, find_math_payload_char_spans, split_think_into_blocks


def load_eval_fingerprints(eval_dir: Path) -> set[str]:
    fps: set[str] = set()
    if not eval_dir.exists():
        return fps
    for jf in eval_dir.glob("*.jsonl"):
        for r in read_jsonl(jf):
            fps.add(_norm_q(str(r.get("question", ""))))
    return fps


def normalize_think_trace(raw: str, gold: str, prune_fluff: bool = False) -> str | None:
    s = raw.strip()
    if "<think>" not in s:
        s = "<think>\n" + s
    if "</think>" not in s:
        return None
    think_body = s.split("<think>", 1)[1].rsplit("</think>", 1)[0].strip()
    tail_part = s.rsplit("</think>", 1)[1].strip()
    if len(think_body) < 40:
        return None
    boxed = extract_last_boxed(tail_part) or extract_last_boxed(s)
    if boxed is None:
        return None
    if "\\boxed{" not in tail_part:
        tail_part = (tail_part + f"\n\nFinal Answer: \\boxed{{{boxed}}}").strip()

    if prune_fluff:
        blocks = split_think_into_blocks(think_body)
        if len(blocks) >= 5:
            kept = [blocks[0]]
            for b in blocks[1:-1]:
                if FLUFF_RE.search(b.strip()):
                    continue
                kept.append(b)
            kept.append(blocks[-1])
            think_body = "\n\n".join(kept)

    return f"<think>\n{think_body}\n</think>\n{tail_part}"


def annotate_spans(assistant_text: str) -> tuple[list[list[int]], list[list[int]]]:
    """Mark math expressions & \\boxed{} as prog spans; prose transitions & </think> as anchor spans."""
    prog_spans: list[list[int]] = []
    anchor_spans: list[list[int]] = []

    if "</think>" not in assistant_text:
        return find_math_payload_char_spans(assistant_text, 0), []

    close_idx = assistant_text.rfind("</think>")
    think_start = assistant_text.find("<think>")
    body_start = think_start + len("<think>") if think_start >= 0 else 0
    if think_start >= 0 and body_start > 0:
        anchor_spans.append([0, body_start])

    body = assistant_text[body_start:close_idx]
    m_spans = find_math_payload_char_spans(body, body_start)
    prog_spans.extend(m_spans)

    # Non-math gaps inside <think> act as anchor spans
    cur = body_start
    for s, e in sorted(m_spans):
        if s > cur + 4:
            anchor_spans.append([cur, s])
        cur = max(cur, e)
    if close_idx > cur + 2:
        anchor_spans.append([cur, close_idx])

    tail_start = close_idx + len("</think>")
    anchor_spans.append([close_idx, tail_start])
    tail = assistant_text[tail_start:]
    bx_idx = tail.rfind("\\boxed{")
    if bx_idx >= 0:
        if bx_idx > 2:
            anchor_spans.append([tail_start, tail_start + bx_idx])
        prog_spans.append([tail_start + bx_idx, len(assistant_text)])
    else:
        prog_spans.append([tail_start, len(assistant_text)])
    return prog_spans, anchor_spans


def run_rollout_shard(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    base = Path(args.base_dir)
    eval_fps = load_eval_fingerprints(base / "data" / "eval")

    # Stratified prompt pool: GSM8K + MATH from raw_train_pool + OpenR1 medium from v2_offpolicy_pool
    seen: set[str] = set()
    easy_med: list[dict[str, Any]] = []
    med_hard: list[dict[str, Any]] = []

    raw_p = base / "data" / "raw_train_pool.jsonl"
    if raw_p.exists():
        for r in read_jsonl(raw_p):
            q = str(r.get("question", "")).strip()
            a = str(r.get("answer", "")).strip()
            fp = _norm_q(q)
            if not q or not a or fp in eval_fps or fp in seen:
                continue
            seen.add(fp)
            src = str(r.get("source", "raw")).lower()
            if "gsm" in src:
                easy_med.append({"id": r.get("id", f"gsm-{len(easy_med)}"), "source": src, "question": q, "answer": a})
            else:
                med_hard.append({"id": r.get("id", f"raw-{len(med_hard)}"), "source": src, "question": q, "answer": a})

    off_p = base / "data" / "v2_offpolicy_pool.jsonl"
    if off_p.exists():
        for r in read_jsonl(off_p):
            q = str(r.get("question", "")).strip()
            a = str(r.get("answer", "")).strip()
            resp = str(r.get("raw_think_response", ""))
            fp = _norm_q(q)
            if not q or not a or fp in eval_fps or fp in seen or len(resp) > 6500:
                continue
            seen.add(fp)
            med_hard.append({"id": r.get("id", f"off-{len(med_hard)}"), "source": r.get("source", "openr1"), "question": q, "answer": a})

    rng = random.Random(2026)
    rng.shuffle(easy_med)
    rng.shuffle(med_hard)

    # Take balanced stratified pool of total_prompts (30% GSM8K/easy, 70% MATH/OpenR1 medium-hard)
    n_easy = min(len(easy_med), int(args.total_prompts * 0.30))
    n_hard = min(len(med_hard), args.total_prompts - n_easy)
    selected = easy_med[:n_easy] + med_hard[:n_hard]
    rng.shuffle(selected)

    shard_items = [r for i, r in enumerate(selected) if i % args.num_shards == args.shard_id]
    print(f"[onpolicy_v3 shard {args.shard_id}/{args.num_shards}] prompts={len(shard_items)} (G={args.group_size}, max_tok={args.max_tokens})", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    llm = LLM(
        model=args.model,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=max(4096, args.max_tokens + 1024),
        gpu_memory_utilization=0.88,
    )
    sp = SamplingParams(
        n=args.group_size,
        temperature=args.temperature,
        top_p=0.95,
        max_tokens=args.max_tokens,
        skip_special_tokens=False,
    )

    prompts = []
    for r in shard_items:
        msgs = [{"role": "user", "content": r["question"] + "\n\n" + INSTR_MATH}]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    t0 = time.time()
    outs = llm.generate(prompts, sp)
    pairs: list[dict[str, Any]] = []
    n_same_acc_pairs = 0
    n_wrong_rej_pairs = 0

    for r, out in zip(shard_items, outs):
        gold = r["answer"]
        correct_cands: list[tuple[int, str]] = []
        wrong_cands: list[tuple[int, str]] = []
        for comp in out.outputs:
            n_toks = len(comp.token_ids)
            txt = comp.text.strip()
            if not txt.startswith("<think>"):
                txt = "<think>\n" + txt
            if (comp.finish_reason != "length") and ("</think>" in txt) and verify_math_answer(txt, gold, truncated=False, require_think_close=True):
                normed = normalize_think_trace(txt, gold, prune_fluff=True)
                if normed is not None:
                    correct_cands.append((n_toks, normed))
            else:
                wrong_cands.append((n_toks, txt))

        if not correct_cands:
            continue
        correct_cands.sort(key=lambda x: x[0])
        c_toks, chosen = correct_cands[0]

        rejected = ""
        r_toks = 0
        pair_type = ""
        # Prefer pure brevity preference pair (longest correct vs shortest correct) when gap >= 1.35x
        if len(correct_cands) >= 2 and correct_cands[-1][0] >= int(max(c_toks + 140, c_toks * 1.35)):
            r_toks, rejected = correct_cands[-1]
            pair_type = "correct_brevity"
            n_same_acc_pairs += 1
        elif wrong_cands:
            wrong_cands.sort(key=lambda x: x[0], reverse=True)
            r_toks, rejected = wrong_cands[0]
            pair_type = "wrong_or_trunc"
            n_wrong_rej_pairs += 1
        elif len(correct_cands) >= 2 and correct_cands[-1][0] > c_toks + 60:
            r_toks, rejected = correct_cands[-1]
            pair_type = "correct_brevity_mild"
            n_same_acc_pairs += 1
        else:
            continue

        prog_spans, anchor_spans = annotate_spans(chosen)
        pairs.append({
            "id": f"onpol_v3_s{args.shard_id}_{len(pairs)}",
            "source": f"onpolicy_{r['source']}",
            "pair_type": pair_type,
            "question": r["question"],
            "answer": gold,
            "chosen": chosen,
            "rejected": rejected,
            "chosen_toks": c_toks,
            "rejected_toks": r_toks,
            "prog_char_spans": prog_spans,
            "anchor_char_spans": anchor_spans,
        })

    out_p = Path(args.output)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_p, pairs)
    mean_c = sum(p["chosen_toks"] for p in pairs) / max(1, len(pairs))
    mean_r = sum(p["rejected_toks"] for p in pairs) / max(1, len(pairs))
    print(
        f"[onpolicy_v3 shard {args.shard_id}] done in {(time.time()-t0)/60.0:.1f}m | "
        f"pairs={len(pairs)}/{len(shard_items)} (brevity={n_same_acc_pairs}, wrong={n_wrong_rej_pairs}) | "
        f"mean_toks: {mean_r:.0f} -> {mean_c:.0f} ({100.0*mean_c/max(1.0,mean_r):.1f}%)",
        flush=True,
    )


def build_mid_stride_from_v2(loop_row: dict[str, Any], over_row: dict[str, Any]) -> str:
    """Construct a ~36-40% block-retention sweet-spot trace sitting between overfold_v2 (20%) and loopstride_v2 (58%)."""
    l_txt = str(loop_row["assistant_text"])
    o_txt = str(over_row["assistant_text"])
    if "</think>" not in l_txt or "</think>" not in o_txt:
        return o_txt
    l_body = l_txt.split("<think>", 1)[1].rsplit("</think>", 1)[0].strip()
    o_body = o_txt.split("<think>", 1)[1].rsplit("</think>", 1)[0].strip()
    tail = l_txt.rsplit("</think>", 1)[1].strip()

    l_blocks = [b.strip() for b in l_body.split("\n\n") if b.strip()]
    o_set = {b.strip() for b in o_body.split("\n\n") if b.strip()}
    if len(l_blocks) <= 4:
        return l_txt

    kept: list[str] = []
    extra_toggle = 0
    for idx, b in enumerate(l_blocks):
        if idx == 0 or idx == len(l_blocks) - 1 or b in o_set:
            kept.append(b)
        elif not FLUFF_RE.search(b):
            extra_toggle += 1
            if extra_toggle % 2 == 1:
                kept.append(b)
    return "<think>\n" + "\n\n".join(kept) + "\n</think>\n" + tail


def run_merge(args: argparse.Namespace) -> None:
    base = Path(args.base_dir)
    shard_files = sorted((base / "data").glob("v3_onpol.shard*.jsonl"))
    onpol_pairs: list[dict[str, Any]] = []
    for sf in shard_files:
        onpol_pairs.extend(read_jsonl(sf))

    # Build matched counterfactual mid-stride vs clean_full DPO pairs from already-compiled compiled_v2_14b
    cdir = base / "data" / "compiled_v2_14b"
    full_map = {r["id"]: r for r in read_jsonl(cdir / "clean_full_v2.jsonl")}
    loop_map = {r["id"]: r for r in read_jsonl(cdir / "loopstride_v2.jsonl")}
    over_map = {r["id"]: r for r in read_jsonl(cdir / "overfold_v2.jsonl")}

    off_pairs: list[dict[str, Any]] = []
    common_ids = [i for i in loop_map if i in full_map and i in over_map]
    rng = random.Random(42)
    rng.shuffle(common_ids)
    for cid in common_ids:
        fr = full_map[cid]
        lr = loop_map[cid]
        orow = over_map[cid]
        mid_txt = build_mid_stride_from_v2(lr, orow)
        full_txt = str(fr["assistant_text"])
        if len(mid_txt) < 250 or len(mid_txt) > 5800 or len(full_txt) > 9500:
            continue
        if len(mid_txt) > 0.72 * len(full_txt):
            continue
        prog_spans, anchor_spans = annotate_spans(mid_txt)
        off_pairs.append({
            "id": f"cf_mid_{cid}",
            "source": "compiled_midstride_v3",
            "pair_type": "counterfactual_mid_vs_full",
            "question": fr["question"],
            "answer": fr["answer"],
            "chosen": mid_txt,
            "rejected": full_txt,
            "chosen_toks": len(mid_txt) // 4,
            "rejected_toks": len(full_txt) // 4,
            "prog_char_spans": prog_spans,
            "anchor_char_spans": anchor_spans,
        })
        if len(off_pairs) >= args.max_offpolicy_pairs:
            break

    # Upsample pure on-policy pairs 2x so Ouro's own T=4 distribution dominates (~50% of training weight)
    merged = onpol_pairs + onpol_pairs + off_pairs
    rng.shuffle(merged)
    out_p = Path(args.output)
    write_jsonl(out_p, merged)

    stats = {
        "onpolicy_unique_pairs": len(onpol_pairs),
        "onpolicy_upsampled_2x": len(onpol_pairs) * 2,
        "counterfactual_mid_pairs": len(off_pairs),
        "total_training_pairs": len(merged),
        "avg_chosen_chars": round(sum(len(x["chosen"]) for x in merged) / max(1, len(merged)), 1),
        "avg_rejected_chars": round(sum(len(x["rejected"]) for x in merged) / max(1, len(merged)), 1),
        "char_ratio_pct": round(
            100.0 * sum(len(x["chosen"]) for x in merged) / max(1, sum(len(x["rejected"]) for x in merged)), 2
        ),
    }
    (out_p.parent / "v3_dpo_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[onpolicy_v3 merge] {json.dumps(stats)}", flush=True)


def run_build_sgpcot_dpo(args: argparse.Namespace) -> None:
    """Build an exact budget-, problem-, and length-matched SGP-CoT (ACL 2026) baseline DPO dataset:
    - Uses shallow r=1 (single-pass, loop-agnostic) block likelihood `nll_r1` on the exact same 1,300 problems
      from `clean_full_v2.jsonl`, matching each problem's exact character budget to `v3_onpolicy_dpo.jsonl`!
    - Combines with the exact same on-policy preference pairs so ONLY `(r=1 shallow pruning + vanilla DPO)` vs
      `(r=4 loop-aware pruning + L_prog + L_anchor + T=5)` differs!
    """
    import torch
    from .ouro_utils import chunked_token_nll, format_chat_prompt_clean, forward_all_loops, get_lm_head, load_model_and_tokenizer

    base = Path(args.base_dir)
    v3_pairs = read_jsonl(base / "data" / "v3_onpolicy_dpo.jsonl")
    onpol_rows = [r for r in v3_pairs if not str(r["id"]).startswith("cf_mid_")]
    cf_targets = [r for r in v3_pairs if str(r["id"]).startswith("cf_mid_")]

    ouro14 = "/data/ibu-bi-ai-share-disk/zk/project/ourloop/models/hf/Ouro-1.4B-Thinking"
    model, tok = load_model_and_tokenizer(ouro14, device="cuda", total_ut_steps=1)
    model.eval()
    lm_head = get_lm_head(model)
    sep_ids = tok("\n\n", add_special_tokens=False)["input_ids"]

    sgp_cf_rows: list[dict[str, Any]] = []
    t0 = time.time()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i, ref_r in enumerate(cf_targets):
            full_txt = str(ref_r["rejected"])
            target_len = len(str(ref_r["chosen"]))
            if "</think>" not in full_txt:
                continue
            body = full_txt.split("<think>", 1)[1].rsplit("</think>", 1)[0].strip()
            tail = full_txt.rsplit("</think>", 1)[1].strip()
            blocks = split_think_into_blocks(body)
            m = len(blocks)
            if m <= 4:
                sgp_cf_rows.append({**ref_r, "source": "sgpcot_r1"})
                continue

            p_str = format_chat_prompt_clean(tok, str(ref_r["question"]).strip() + "\n\n" + INSTR_MATH)
            if not p_str.rstrip().endswith("<think>"):
                p_str = p_str + "<think>\n"
            p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
            seq_ids = list(p_ids)
            blk_ranges: list[tuple[int, int]] = []
            for b in blocks:
                bs = len(seq_ids)
                bids = tok(b, add_special_tokens=False)["input_ids"] or sep_ids
                seq_ids.extend(bids)
                be = len(seq_ids)
                seq_ids.extend(sep_ids)
                blk_ranges.append((bs, be))

            if len(seq_ids) > 3400:
                seq_ids = seq_ids[:3400]
            inp = torch.tensor([seq_ids[:-1]], dtype=torch.long, device="cuda")
            tgt = torch.tensor(seq_ids[1:], dtype=torch.long, device="cuda")
            hl, _ = forward_all_loops(model, inp, use_cache=False)
            ans_s = max(0, len(p_ids) - 1)
            nll_r1 = chunked_token_nll(lm_head, hl[0][0, ans_s:], tgt[ans_s:], chunk_size=512)

            # SGP-CoT shallow r=1 self-guided utility score (mean r=1 NLL / information content per segment)
            r1_scores: list[float] = [999.0] * m
            for j in range(1, m - 1):
                bs, be = blk_ranges[j]
                rs = max(0, (bs - 1) - ans_s)
                re_i = min(int(nll_r1.numel()), max(rs + 1, (be - 1) - ans_s))
                r1_scores[j] = float(nll_r1[rs:re_i].mean().item()) if re_i > rs else 0.0

            # Greedily drop lowest r=1 utility blocks until length matches ref_r["chosen"]!
            kept_set = set(range(m))
            for idx in sorted(range(1, m - 1), key=lambda k: r1_scores[k]):
                cur_len = sum(len(blocks[k]) + 2 for k in kept_set) + len(tail) + 18
                if cur_len <= target_len or len(kept_set) <= 3:
                    break
                kept_set.remove(idx)
            kept_blks = [blocks[k] for k in sorted(kept_set)]
            sgp_chosen = "<think>\n" + "\n\n".join(kept_blks) + "\n</think>\n" + tail
            sgp_cf_rows.append({
                **ref_r,
                "id": ref_r["id"].replace("cf_mid_", "sgpcot_r1_"),
                "source": "sgpcot_r1",
                "chosen": sgp_chosen,
                "prog_char_spans": [],
                "anchor_char_spans": [],
            })
            if (i + 1) % 300 == 0:
                print(f"  [sgpcot_r1] {i+1}/{len(cf_targets)} ({time.time()-t0:.1f}s)", flush=True)

    merged = onpol_rows + sgp_cf_rows
    random.Random(42).shuffle(merged)
    out_p = Path(args.output)
    write_jsonl(out_p, merged)
    c_ratio = 100.0 * sum(len(x["chosen"]) for x in merged) / max(1, sum(len(x["rejected"]) for x in merged))
    print(f"[sgpcot_r1] saved {len(merged)} matched SGP-CoT pairs (char_ratio={c_ratio:.2f}%) -> {out_p} in {(time.time()-t0)/60.0:.1f}m", flush=True)


def run_build_pure_sgpcot_dpo(args: argparse.Namespace) -> None:
    """Build a 100% uncontaminated Pure SGP-CoT (ACL 2026) baseline dataset (2,462 pairs, 59.8% char ratio):
    - ZERO LoopStride T=4 on-policy rollouts leaked in!
    - Takes 2,462 verified traces from `clean_full_v2.jsonl`, scores each semantic block exclusively with
      shallow single-pass `r=1` likelihood (`nll_r1`), and prunes each trace to 59.8% length to match
      `v3_onpolicy_dpo.jsonl` in exact pair count (`2,462`) and exact compression ratio (`59.8%`)!
    """
    import torch
    from .ouro_utils import chunked_token_nll, format_chat_prompt_clean, forward_all_loops, get_lm_head, load_model_and_tokenizer

    base = Path(args.base_dir)
    full_pool = read_jsonl(base / "data" / "compiled_v2_14b" / "clean_full_v2.jsonl")
    rng = random.Random(2026)
    rng.shuffle(full_pool)

    ouro14 = "/data/ibu-bi-ai-share-disk/zk/project/ourloop/models/hf/Ouro-1.4B-Thinking"
    model, tok = load_model_and_tokenizer(ouro14, device="cuda", total_ut_steps=1)
    model.eval()
    lm_head = get_lm_head(model)
    sep_ids = tok("\n\n", add_special_tokens=False)["input_ids"]

    pairs: list[dict[str, Any]] = []
    t0 = time.time()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for r in full_pool:
            full_txt = str(r["assistant_text"])
            if "</think>" not in full_txt or len(full_txt) > 9000 or len(full_txt) < 400:
                continue
            target_len = int(len(full_txt) * 0.598)
            body = full_txt.split("<think>", 1)[1].rsplit("</think>", 1)[0].strip()
            tail = full_txt.rsplit("</think>", 1)[1].strip()
            blocks = split_think_into_blocks(body)
            m = len(blocks)
            if m <= 4:
                continue

            p_str = format_chat_prompt_clean(tok, str(r["question"]).strip() + "\n\n" + INSTR_MATH)
            if not p_str.rstrip().endswith("<think>"):
                p_str = p_str + "<think>\n"
            p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
            seq_ids = list(p_ids)
            blk_ranges: list[tuple[int, int]] = []
            for b in blocks:
                bs = len(seq_ids)
                bids = tok(b, add_special_tokens=False)["input_ids"] or sep_ids
                seq_ids.extend(bids)
                be = len(seq_ids)
                seq_ids.extend(sep_ids)
                blk_ranges.append((bs, be))

            if len(seq_ids) > 3400:
                continue
            inp = torch.tensor([seq_ids[:-1]], dtype=torch.long, device="cuda")
            tgt = torch.tensor(seq_ids[1:], dtype=torch.long, device="cuda")
            hl, _ = forward_all_loops(model, inp, use_cache=False)
            ans_s = max(0, len(p_ids) - 1)
            nll_r1 = chunked_token_nll(lm_head, hl[0][0, ans_s:], tgt[ans_s:], chunk_size=512)

            r1_scores: list[float] = [999.0] * m
            for j in range(1, m - 1):
                bs, be = blk_ranges[j]
                rs = max(0, (bs - 1) - ans_s)
                re_i = min(int(nll_r1.numel()), max(rs + 1, (be - 1) - ans_s))
                r1_scores[j] = float(nll_r1[rs:re_i].mean().item()) if re_i > rs else 0.0

            kept_set = set(range(m))
            for idx in sorted(range(1, m - 1), key=lambda k: r1_scores[k]):
                cur_len = sum(len(blocks[k]) + 2 for k in kept_set) + len(tail) + 18
                if cur_len <= target_len or len(kept_set) <= 3:
                    break
                kept_set.remove(idx)
            kept_blks = [blocks[k] for k in sorted(kept_set)]
            sgp_chosen = "<think>\n" + "\n\n".join(kept_blks) + "\n</think>\n" + tail
            pairs.append({
                "id": f"pure_sgp_{r['id']}",
                "source": "pure_sgpcot_r1",
                "pair_type": "r1_pruned_vs_full",
                "question": r["question"],
                "answer": r["answer"],
                "chosen": sgp_chosen,
                "rejected": full_txt,
                "prog_char_spans": [],
                "anchor_char_spans": [],
            })
            if len(pairs) >= 2462:
                break
            if len(pairs) % 500 == 0:
                print(f"  [pure_sgpcot_r1] {len(pairs)}/2462 ({time.time()-t0:.1f}s)", flush=True)

    write_jsonl(args.output, pairs)
    c_ratio = 100.0 * sum(len(x["chosen"]) for x in pairs) / max(1, sum(len(x["rejected"]) for x in pairs))
    print(f"[pure_sgpcot_r1] saved {len(pairs)} pairs (char_ratio={c_ratio:.2f}%) -> {args.output} in {(time.time()-t0)/60.0:.1f}m", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("rollout", "merge", "build_sgpcot_dpo", "build_pure_sgpcot_dpo"), required=True)
    ap.add_argument("--base-dir", default="/data/ibu-bi-ai-share-disk/zk/project/loopstride")
    ap.add_argument("--model", default="/data/ibu-bi-ai-share-disk/zk/project/loopstride/runs_v2/loopstride_v2_14b")
    ap.add_argument("--output", required=True)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--total-prompts", type=int, default=760)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=2560)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--max-offpolicy-pairs", type=int, default=1300)
    args = ap.parse_args()

    if args.mode == "rollout":
        run_rollout_shard(args)
    elif args.mode == "merge":
        run_merge(args)
    elif args.mode == "build_sgpcot_dpo":
        run_build_sgpcot_dpo(args)
    else:
        run_build_pure_sgpcot_dpo(args)


if __name__ == "__main__":
    main()
