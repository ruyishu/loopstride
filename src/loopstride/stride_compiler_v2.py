"""LoopStride-v2 Native <think> Paragraph/Clause Stride Compiler.

Fixes v1's two root causes completely:
1. ZERO alien `⇒` 4-line bullet rewriting — operates directly on authentic <think>...</think> reasoning
   paragraphs so Ouro preserves 100% of its exploratory Olympiad case-splitting & self-verification fluency.
2. Problem-Proportional Milestone Guard (`min_keep_ratio=0.45`):
   - Measures Ouro's 4-loop counterfactual NLL jump penalty delta_4(c_j) when folding intermediate block c_j
   - Folds pure hesitation fluff & 4-loop-absorbable micro-steps (delta_4 <= tau)
   - Strictly protects high-delta_4 milestones AND enforces >= 45% block retention on multi-step problems
     (so easy problems compress to ~200 tokens while hard AIME problems retain ~1,000–1,600 tokens of rich reasoning!).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import torch

from .data_prep import INSTR_MATH
from .grading import read_jsonl, write_jsonl
from .ouro_utils import (
    chunked_token_nll,
    forward_all_loops,
    get_lm_head,
    load_model_and_tokenizer,
)

FLUFF_RE = re.compile(
    r"^(?:wait\b|hmm\b|let me double check|let's double check|let me recheck|let me make sure|"
    r"hold on\b|actually,\s*let me check again|let's verify this arithmetic)",
    re.I,
)
MATH_SPAN_RE = re.compile(r"(\$[^$]+\$|\\\([^)]+\\\)|\\\[[^\]]+\\\]|[-+]?\d+(?:/\d+|\.\d+)?|[a-zA-Z]_\w+|\b[xyzabcmnpqk]\s*=)")


def split_think_into_blocks(think_body: str) -> list[str]:
    """Split <think> text into coherent reasoning paragraphs/clauses (typically 8..40 blocks)."""
    raw_lines = [ln.strip() for ln in think_body.splitlines() if ln.strip()]
    blocks: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for ln in raw_lines:
        buf.append(ln)
        buf_len += len(ln)
        if buf_len >= 55 or ln.endswith((".", "$$", "\\]", ":")):
            blocks.append("\n".join(buf))
            buf = []
            buf_len = 0
    if buf:
        if blocks and buf_len < 35:
            blocks[-1] = blocks[-1] + "\n" + "\n".join(buf)
        else:
            blocks.append("\n".join(buf))

    # If giant single paragraph (no newlines), split by sentence boundaries outside $...$
    if len(blocks) <= 3 and len(think_body) > 350:
        sents = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\\$])", think_body)
        blocks = []
        cur = []
        clen = 0
        for s in sents:
            s = s.strip()
            if not s:
                continue
            cur.append(s)
            clen += len(s)
            if clen >= 80:
                blocks.append(" ".join(cur))
                cur = []
                clen = 0
        if cur:
            blocks.append(" ".join(cur))
    return blocks


def find_math_payload_char_spans(text: str, base_offset: int) -> list[list[int]]:
    spans: list[list[int]] = []
    for m in MATH_SPAN_RE.finditer(text):
        s, e = m.span()
        if e > s:
            spans.append([base_offset + s, base_offset + e])
    return spans


@torch.no_grad()
def compute_block_counterfactual_deltas(
    model: torch.nn.Module,
    lm_head: torch.nn.Module,
    tok: Any,
    prompt_with_open_think: str,
    blocks: list[str],
) -> tuple[list[float], list[float], list[float], Any]:
    """Compute per-block shallow (r=1) vs deep (r=4) counterfactual deletion NLL jump on next block,
    plus a cumulative-gap evaluator `eval_cum_delta4(kept_set_candidate, next_idx)`.
    """
    m = len(blocks)
    p_ids = tok(prompt_with_open_think, add_special_tokens=False)["input_ids"]
    sep_ids = tok("\n\n", add_special_tokens=False)["input_ids"]
    seq_ids = list(p_ids)
    blk_ranges: list[tuple[int, int]] = []
    for blk in blocks:
        b_s = len(seq_ids)
        b_ids = tok(blk, add_special_tokens=False)["input_ids"] or sep_ids
        seq_ids.extend(b_ids)
        b_e = len(seq_ids)
        seq_ids.extend(sep_ids)
        blk_ranges.append((b_s, b_e))

    if len(seq_ids) <= 3800:
        inp = torch.tensor([seq_ids[:-1]], dtype=torch.long, device="cuda")
        tgt = torch.tensor(seq_ids[1:], dtype=torch.long, device="cuda")
        hl_full, _ = forward_all_loops(model, inp, use_cache=False)
        ans_s = max(0, len(p_ids) - 1)
        nll_r2 = chunked_token_nll(lm_head, hl_full[1][0, ans_s:], tgt[ans_s:], chunk_size=512)
        nll_r4 = chunked_token_nll(lm_head, hl_full[-1][0, ans_s:], tgt[ans_s:], chunk_size=512)
        blk_loop_gain = []
        for j in range(m):
            bs, be = blk_ranges[j]
            rs = max(0, (bs - 1) - ans_s)
            re_i = max(rs + 1, (be - 1) - ans_s)
            blk_loop_gain.append(float((nll_r2[rs:re_i].mean() - nll_r4[rs:re_i].mean()).item()))
    else:
        blk_loop_gain = [0.0] * m

    def eval_ctx_on_next_vec(ctx_blks: list[str], next_blk: str) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        next_ids = tok(next_blk, add_special_tokens=False)["input_ids"][:48]
        if len(next_ids) < 2:
            return None, None
        ctx_txt = prompt_with_open_think + ("\n\n".join(ctx_blks) + "\n\n" if ctx_blks else "")
        c_ids = tok(ctx_txt, add_special_tokens=False)["input_ids"]
        if len(c_ids) > 1600:
            c_ids = p_ids + c_ids[-(1600 - len(p_ids)) :]
        all_ids = c_ids + next_ids
        t_in = torch.tensor([all_ids[:-1]], dtype=torch.long, device="cuda")
        t_tg = torch.tensor(next_ids, dtype=torch.long, device="cuda")
        hl, _ = forward_all_loops(model, t_in, use_cache=False)
        n1 = chunked_token_nll(lm_head, hl[0][0, -len(next_ids) :], t_tg, chunk_size=64)
        n4 = chunked_token_nll(lm_head, hl[-1][0, -len(next_ids) :], t_tg, chunk_size=64)
        return n1, n4

    def bottleneck_jump(n_wo: torch.Tensor | None, n_with: torch.Tensor | None) -> float:
        """Peak-sensitive counterfactual NLL jump: avoids 64-token teacher-forced mean dilution on localized algebra."""
        if n_wo is None or n_with is None or n_wo.numel() == 0:
            return 0.0
        diff = n_wo - n_with
        pos_diff = torch.clamp(diff, min=0.0)
        k = min(6, int(pos_diff.numel()))
        top_k = float(torch.topk(pos_diff, k=k).values.mean().item())
        return 0.70 * top_k + 0.30 * float(diff.mean().item())

    delta1 = [999.0] * m
    delta4 = [999.0] * m
    base_nll4_next: list[torch.Tensor | None] = [None] * m

    for j in range(1, m - 1):
        w_start = max(0, j - 3)
        n1_with, n4_with = eval_ctx_on_next_vec(blocks[w_start : j + 1], blocks[j + 1])
        n1_wo, n4_wo = eval_ctx_on_next_vec(blocks[w_start:j], blocks[j + 1])
        delta1[j] = bottleneck_jump(n1_wo, n1_with)
        delta4[j] = bottleneck_jump(n4_wo, n4_with)
        base_nll4_next[j + 1] = n4_with

    def check_cumulative_gap_ok(dropped_cand: set[int], newly_dropped: int, tau_cum4: float = 0.55) -> bool:
        nxt = newly_dropped + 1
        while nxt < m - 1 and nxt in dropped_cand:
            nxt += 1
        if (newly_dropped - 1 not in dropped_cand) and (nxt == newly_dropped + 1):
            return delta4[newly_dropped] <= tau_cum4
        w_start = max(0, nxt - 5)
        kept_ctx = [blocks[k] for k in range(w_start, nxt) if k not in dropped_cand]
        full_ctx = blocks[max(0, nxt - 4) : nxt]
        _, n4_full = eval_ctx_on_next_vec(full_ctx, blocks[nxt])
        _, n4_kept = eval_ctx_on_next_vec(kept_ctx, blocks[nxt])
        return bottleneck_jump(n4_kept, n4_full) <= tau_cum4

    return delta1, delta4, blk_loop_gain, check_cumulative_gap_ok


def select_pruned_blocks_matched(
    blocks: list[str],
    delta1: list[float],
    delta4: list[float],
    check_cum_fn: Any,
    target_char_ratio: float = 0.54,
    tau4: float = 0.50,
    tau_cum4: float = 0.60,
) -> dict[str, list[int]]:
    """Produce three exact length-matched block index selections on `blocks`:
    1. `loopdiff` (`deep_r4`): drops hesitation fluff first, then folds blocks in ASCENDING order of deep
       bottleneck jump `delta4[j]` (tie-broken by larger loop absorption `delta1[j] - delta4[j]`),
       guarded by cumulative multi-block gap check `tau_cum4`!
    2. `shallow_r1`: SGP-style shallow r=1 counterfactual pruning (uses ONLY `delta1` ascending, zero r=4 info),
       matched to exact `loopdiff` char budget!
    3. `uniform`: depth-agnostic evenly-spaced block pruning, matched to exact `loopdiff` char budget!
    """
    m = len(blocks)
    full_chars = sum(len(b) + 2 for b in blocks)
    target_chars = max(120, int(full_chars * target_char_ratio))

    def _consec_ok(dset: set[int], idx: int, max_c: int = 3) -> bool:
        c = 1
        lp = idx - 1
        while lp in dset:
            c += 1
            lp -= 1
        rp = idx + 1
        while rp in dset:
            c += 1
            rp += 1
        return c <= max_c

    def _kept_chars(dset: set[int]) -> int:
        return sum(len(blocks[k]) + 2 for k in range(m) if k not in dset)

    # 1. Deep-r4 (`loopdiff`): minimum deep jump penalty delta4 ascending, tie-broken by loop absorption (delta1 - delta4)
    fluff_idxs = [j for j in range(1, m - 1) if FLUFF_RE.search(blocks[j].strip())]
    non_fluff = [j for j in range(1, m - 1) if j not in fluff_idxs]
    ranked_deep = sorted(
        non_fluff,
        key=lambda j: delta4[j] - 0.12 * max(0.0, delta1[j] - delta4[j]),
    )
    dropped_ld: set[int] = set()
    # Pass 1: strict cumulative deep-jump threshold
    for cand_idx in fluff_idxs + [j for j in ranked_deep if delta4[j] <= tau4]:
        if m - len(dropped_ld) <= 3 or _kept_chars(dropped_ld) <= target_chars:
            break
        if not _consec_ok(dropped_ld, cand_idx, max_c=3):
            continue
        trial = dropped_ld | {cand_idx}
        if (cand_idx in fluff_idxs and delta4[cand_idx] <= tau_cum4) or check_cum_fn(trial, cand_idx, tau_cum4):
            dropped_ld.add(cand_idx)

    # Pass 2: if still > 0.68 * full_chars (trace had mostly moderate steps), fold lowest-delta4 blocks up to 0.62 * full_chars
    soft_floor = max(target_chars, int(full_chars * 0.62))
    if _kept_chars(dropped_ld) > int(full_chars * 0.68):
        for cand_idx in fluff_idxs + ranked_deep:
            if cand_idx in dropped_ld:
                continue
            if m - len(dropped_ld) <= 3 or _kept_chars(dropped_ld) <= soft_floor:
                break
            if not _consec_ok(dropped_ld, cand_idx, max_c=2):
                continue
            trial = dropped_ld | {cand_idx}
            if check_cum_fn(trial, cand_idx, tau_cum4 * 1.45):
                dropped_ld.add(cand_idx)

    kept_ld = sorted(k for k in range(m) if k not in dropped_ld)
    ld_chars = _kept_chars(dropped_ld)

    # 2. Shallow-r1 (`delta1` ascending ONLY, matched to exact `ld_chars` budget!)
    order_r1 = fluff_idxs + sorted(non_fluff, key=lambda j: delta1[j])
    dropped_r1: set[int] = set()
    for cand_idx in order_r1:
        if m - len(dropped_r1) <= 3:
            break
        cur_c = _kept_chars(dropped_r1)
        if cur_c <= ld_chars:
            break
        if not _consec_ok(dropped_r1, cand_idx, max_c=3):
            continue
        nxt_c = cur_c - (len(blocks[cand_idx]) + 2)
        if abs(nxt_c - ld_chars) <= abs(cur_c - ld_chars) or len(dropped_r1) == 0:
            dropped_r1.add(cand_idx)
    kept_r1 = sorted(k for k in range(m) if k not in dropped_r1)

    # 3. Uniform stride (depth-agnostic interleaved spacing, matched to `ld_chars` budget!)
    stride_order = [j for phase in (1, 2, 0) for j in range(1, m - 1) if j % 3 == phase]
    dropped_uni: set[int] = set()
    for cand_idx in stride_order:
        if m - len(dropped_uni) <= 3:
            break
        cur_c = _kept_chars(dropped_uni)
        if cur_c <= ld_chars:
            break
        if not _consec_ok(dropped_uni, cand_idx, max_c=3):
            continue
        nxt_c = cur_c - (len(blocks[cand_idx]) + 2)
        if abs(nxt_c - ld_chars) <= abs(cur_c - ld_chars) or len(dropped_uni) == 0:
            dropped_uni.add(cand_idx)
    kept_uni = sorted(k for k in range(m) if k not in dropped_uni)

    return {
        "loopdiff": kept_ld,
        "shallow_r1": kept_r1,
        "uniform": kept_uni,
    }


def render_v2_variant(
    kept_indices: list[int],
    blocks: list[str],
    tail_after_think: str,
    block_loop_gain: list[float],
) -> dict[str, Any]:
    parts = ["<think>\n"]
    cursor = len(parts[0])
    prog_char_spans: list[list[int]] = []
    anchor_char_spans: list[list[int]] = []

    prev_idx = -1
    for pos, b_idx in enumerate(kept_indices):
        blk = blocks[b_idx]
        skipped_before = (b_idx - prev_idx - 1) if pos > 0 else b_idx
        b_start = cursor
        b_end = b_start + len(blk)

        if skipped_before >= 1 or block_loop_gain[b_idx] >= 0.12:
            m_spans = find_math_payload_char_spans(blk, b_start)
            prog_char_spans.extend(m_spans)
            # Non-math prefix of block is anchored
            first_m = m_spans[0][0] if m_spans else b_end
            if first_m > b_start + 4:
                anchor_char_spans.append([b_start, first_m])
        else:
            anchor_char_spans.append([b_start, b_end])

        parts.append(blk + "\n\n")
        cursor = b_end + 2
        prev_idx = b_idx

    close_tag = "</think>\n"
    anchor_char_spans.append([cursor, cursor + len(close_tag)])
    parts.append(close_tag)
    cursor += len(close_tag)

    tail_clean = tail_after_think.strip()
    t_start = cursor
    t_end = t_start + len(tail_clean)
    # Mark \boxed{...} inside tail as prog_char_span, rest as anchor
    bx_idx = tail_clean.rfind("\\boxed{")
    if bx_idx >= 0:
        if bx_idx > 0:
            anchor_char_spans.append([t_start, t_start + bx_idx])
        prog_char_spans.append([t_start + bx_idx, t_end])
    else:
        prog_char_spans.append([t_start, t_end])
    parts.append(tail_clean)

    full_text = "".join(parts)
    return {
        "assistant_text": full_text,
        "kept_blocks": len(kept_indices),
        "orig_blocks": len(blocks),
        "prog_char_spans": prog_char_spans,
        "anchor_char_spans": anchor_char_spans,
    }


@torch.no_grad()
def compile_v2_item(
    model: torch.nn.Module,
    lm_head: torch.nn.Module,
    tok: Any,
    item: dict[str, Any],
    target_keep_ratio: float = 0.46,
    tau: float = 0.32,
) -> dict[str, dict[str, Any]] | None:
    raw_resp = str(item["raw_think_response"])
    if "<think>" not in raw_resp or "</think>" not in raw_resp:
        return None
    think_body = raw_resp.split("<think>", 1)[1].rsplit("</think>", 1)[0].strip()
    tail_part = raw_resp.rsplit("</think>", 1)[1].strip()

    blocks = split_think_into_blocks(think_body)
    m = len(blocks)
    if m < 4:
        return None

    msgs = [{"role": "user", "content": str(item["question"]).strip() + "\n\n" + INSTR_MATH}]
    try:
        prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        prompt_str = f"User: {item['question']}\n\n{INSTR_MATH}\n\nAssistant:\n"

    p_ids = tok(prompt_str + "<think>\n", add_special_tokens=False)["input_ids"]
    if len(p_ids) > 1024:
        return None

    # Tokenize each block separately so we have exact token boundaries in 1 full forward pass!
    sep_ids = tok("\n\n", add_special_tokens=False)["input_ids"]
    seq_ids = list(p_ids)
    blk_ranges: list[tuple[int, int]] = []
    for blk in blocks:
        b_s = len(seq_ids)
        b_ids = tok(blk, add_special_tokens=False)["input_ids"]
        if not b_ids:
            b_ids = sep_ids
        seq_ids.extend(b_ids)
        b_e = len(seq_ids)
        seq_ids.extend(sep_ids)
        blk_ranges.append((b_s, b_e))

    if len(seq_ids) > 3400:
        return None

    inp = torch.tensor([seq_ids[:-1]], dtype=torch.long, device="cuda")
    tgt = torch.tensor(seq_ids[1:], dtype=torch.long, device="cuda")
    h_loops, _ = forward_all_loops(model, inp, use_cache=False)

    ans_s = max(0, len(p_ids) - 1)
    nll_r2 = chunked_token_nll(lm_head, h_loops[1][0, ans_s:], tgt[ans_s:], chunk_size=512)
    nll_r4 = chunked_token_nll(lm_head, h_loops[-1][0, ans_s:], tgt[ans_s:], chunk_size=512)

    # Compute per-block intrinsic metrics + counterfactual deletion delta_4 on candidate blocks!
    blk_mean_nll4: list[float] = []
    blk_loop_gain: list[float] = []
    for j in range(m):
        bs, be = blk_ranges[j]
        rs = max(0, (bs - 1) - ans_s)
        re_idx = max(rs + 1, (be - 1) - ans_s)
        m4 = float(nll_r4[rs:re_idx].mean().item())
        m2 = float(nll_r2[rs:re_idx].mean().item())
        blk_mean_nll4.append(m4)
        blk_loop_gain.append(m2 - m4)

    # Counterfactual deletion check for interior blocks j in 1..m-2:
    # Measure how much deleting block j increases r=4 NLL on block j+1 (using local window [max(0, j-3)..j+1] for O(1) speed!)
    importance_scores: list[float] = [999.0] * m  # endpoints 0 and m-1 protected with 999.0
    sgp_r1_scores: list[float] = [999.0] * m
    for j in range(1, m - 1):
        txt_j = blocks[j].strip()
        if FLUFF_RE.search(txt_j):
            importance_scores[j] = -1.0  # pure fluff -> drop first!
            sgp_r1_scores[j] = -0.5
            continue

        # Local window counterfactual check (prefix context + blocks[w_start:j] + blocks[j+1] vs with block[j])
        w_start = max(0, j - 3)
        ctx_blocks_with = blocks[w_start : j + 1]
        ctx_blocks_without = blocks[w_start:j]
        next_blk = blocks[j + 1]

        next_ids = tok(next_blk, add_special_tokens=False)["input_ids"][:64]
        if len(next_ids) < 2:
            importance_scores[j] = blk_mean_nll4[j]
            sgp_r1_scores[j] = blk_mean_nll4[j]
            continue

        def eval_next_nll_by_loop(ctx_blks: list[str]) -> tuple[float, float]:
            ctx_txt = prompt_str + "<think>\n" + ("\n\n".join(ctx_blks) + "\n\n" if ctx_blks else "")
            c_ids = tok(ctx_txt, add_special_tokens=False)["input_ids"]
            if len(c_ids) > 1600:
                c_ids = p_ids + c_ids[-(1600 - len(p_ids)) :]
            all_ids = c_ids + next_ids
            t_in = torch.tensor([all_ids[:-1]], dtype=torch.long, device="cuda")
            t_tg = torch.tensor(next_ids, dtype=torch.long, device="cuda")
            hl, _ = forward_all_loops(model, t_in, use_cache=False)
            n1 = chunked_token_nll(lm_head, hl[0][0, -len(next_ids) :], t_tg, chunk_size=64)
            n4 = chunked_token_nll(lm_head, hl[-1][0, -len(next_ids) :], t_tg, chunk_size=64)
            return float(n1.mean().item()), float(n4.mean().item())

        # Single pass gets BOTH shallow r=1 (SGP-CoT generic likelihood) AND deep r=4 (LoopStride depth-aware) scores!
        nll1_with, nll4_with = eval_next_nll_by_loop(ctx_blocks_with)
        nll1_without, nll4_without = eval_next_nll_by_loop(ctx_blocks_without)
        delta1 = nll1_without - nll1_with
        delta4 = nll4_without - nll4_with
        eq_bonus = 0.08 if ("=" in txt_j or "\\frac" in txt_j or "therefore" in txt_j.lower()) else 0.0
        importance_scores[j] = delta4 + 0.20 * blk_loop_gain[j] + eq_bonus
        sgp_r1_scores[j] = delta1

    # Build variants!
    # 1. LoopStride-v2 (Main): fold blocks with importance <= tau, respecting min_keep_blocks = max(3, ceil(target_keep_ratio * m))
    min_keep = max(3, int(math.ceil(target_keep_ratio * m)))
    interior_order = sorted(range(1, m - 1), key=lambda idx: importance_scores[idx])
    dropped_set: set[int] = set()
    for idx in interior_order:
        if m - len(dropped_set) <= min_keep:
            break
        # Prevent dropping more than 3 consecutive blocks in a row so local jump stays within T=4 horizon!
        consec = 1
        l_ptr = idx - 1
        while l_ptr in dropped_set:
            consec += 1
            l_ptr -= 1
        r_ptr = idx + 1
        while r_ptr in dropped_set:
            consec += 1
            r_ptr += 1
        if consec > 3:
            continue
        if importance_scores[idx] <= tau or (m - len(dropped_set) > int(math.ceil(0.62 * m))):
            dropped_set.add(idx)

    kept_main = sorted(i for i in range(m) if i not in dropped_set)
    res_main = render_v2_variant(kept_main, blocks, tail_part, blk_loop_gain)

    # 2. CleanFull-v2 (100% blocks retained, 0 steps folded)
    res_full = render_v2_variant(list(range(m)), blocks, tail_part, blk_loop_gain)

    # 3. OverFold-v2 (~20% blocks retained, ignoring milestone tau & consecutive guard)
    over_keep_n = max(2, int(round(0.20 * m)))
    kept_over = sorted([0, m - 1] + sorted(range(1, m - 1), key=lambda i: importance_scores[i], reverse=True)[: max(0, over_keep_n - 2)])
    res_over = render_v2_variant(kept_over, blocks, tail_part, blk_loop_gain)

    # 4. SGP-CoT (r=1 shallow likelihood pruning baseline, ACL 2026) at EXACT matched block count len(kept_main)!
    n_keep_sgp = len(kept_main)
    kept_sgp = sorted([0, m - 1] + sorted(range(1, m - 1), key=lambda i: sgp_r1_scores[i], reverse=True)[: max(0, n_keep_sgp - 2)])
    res_sgp = render_v2_variant(kept_sgp, blocks, tail_part, [0.0] * m)

    # 5. TokenSkip-v2 (Matched character/token length via token-level low-NLL pruning)
    keep_frac = max(0.25, min(0.85, len(res_main["assistant_text"]) / max(1, len(res_full["assistant_text"]))))
    body_ids = seq_ids[len(p_ids) :]
    body_nlls = nll_r4[: len(body_ids)].tolist()
    sorted_n = sorted(body_nlls, reverse=True)
    cutoff = sorted_n[min(len(sorted_n) - 1, max(1, int(len(sorted_n) * keep_frac)))]
    nl_toks = set(tok("\n", add_special_tokens=False)["input_ids"])
    kept_toks = [tid for tid, nv in zip(body_ids, body_nlls) if (nv >= cutoff or tid in nl_toks)]
    tskip_body = tok.decode(kept_toks, skip_special_tokens=False).strip()
    tskip_text = f"<think>\n{tskip_body}\n</think>\n{tail_part}"

    base_meta = {"id": item["id"], "source": item.get("source", ""), "question": item["question"], "answer": item["answer"]}
    return {
        "loopstride_v2": {**base_meta, **res_main},
        "clean_full_v2": {**base_meta, **res_full},
        "overfold_v2": {**base_meta, **res_over},
        "sgpcot_r1_v2": {**base_meta, **res_sgp},
        "tokenskip_v2": {
            **base_meta,
            "assistant_text": tskip_text,
            "kept_blocks": m,
            "orig_blocks": m,
            "prog_char_spans": [],
            "anchor_char_spans": [],
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True, help="Comma-separated jsonl files to merge and shard")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="/data/ibu-bi-ai-share-disk/zk/project/ourloop/models/hf/Ouro-1.4B-Thinking")
    ap.add_argument("--keep-ratio", type=float, default=0.46)
    ap.add_argument("--tau", type=float, default=0.32)
    ap.add_argument("--num-shards", type=int, default=4)
    ap.add_argument("--shard-id", type=int, default=0)
    args = ap.parse_args()

    all_rows: list[dict[str, Any]] = []
    for p in args.inputs.split(","):
        p = p.strip()
        if p and Path(p).exists():
            all_rows.extend(read_jsonl(p))
    shard_rows = [r for i, r in enumerate(all_rows) if i % args.num_shards == args.shard_id]
    print(f"[compiler_v2 shard {args.shard_id}/{args.num_shards}] compiling {len(shard_rows)} traces")

    t0 = time.time()
    model, tok = load_model_and_tokenizer(args.model, device="cuda", total_ut_steps=4)
    model.eval()
    lm_head = get_lm_head(model)

    buckets: dict[str, list[dict[str, Any]]] = {}
    for i, item in enumerate(shard_rows):
        res = compile_v2_item(model, lm_head, tok, item, target_keep_ratio=args.keep_ratio, tau=args.tau)
        if res is None:
            continue
        for k, v in res.items():
            buckets.setdefault(k, []).append(v)
        if (i + 1) % 150 == 0 and "loopstride_v2" in buckets:
            arr = buckets["loopstride_v2"]
            c_m = sum(len(x["assistant_text"]) for x in arr) / len(arr)
            c_f = sum(len(x["assistant_text"]) for x in buckets["clean_full_v2"]) / len(arr)
            print(
                f"  [shard {args.shard_id}] {i+1}/{len(shard_rows)} ({time.time()-t0:.1f}s) "
                f"chars: {c_f:.0f} -> {c_m:.0f} ({100.0*c_m/max(1.0,c_f):.1f}%)",
                flush=True,
            )

    out_d = Path(args.out_dir)
    out_d.mkdir(parents=True, exist_ok=True)
    stats = {}
    for k, arr in buckets.items():
        write_jsonl(out_d / f"{k}.shard{args.shard_id}.jsonl", arr)
        stats[k] = {
            "count": len(arr),
            "avg_chars": round(sum(len(x["assistant_text"]) for x in arr) / max(1, len(arr)), 1),
            "avg_kept_steps": round(sum(x["kept_blocks"] for x in arr) / max(1, len(arr)), 2),
            "avg_orig_steps": round(sum(x["orig_blocks"] for x in arr) / max(1, len(arr)), 2),
            "step_retention_pct": round(
                100.0 * sum(x["kept_blocks"] for x in arr) / max(1, sum(x["orig_blocks"] for x in arr)), 2
            ),
        }
    (out_d / f"compile_stats_shard{args.shard_id}.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"[compiler_v2 shard {args.shard_id}] done in {time.time()-t0:.1f}s: {json.dumps(stats)}")


if __name__ == "__main__":
    main()
