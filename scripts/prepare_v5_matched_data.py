#!/usr/bin/env python3
"""Prepare 100% Confound-Free Matched Datasets for v5 Surgical Experiments:

1. `--mode match_sft_ids`:
   - Computes exact intersection of problem IDs that fit within `max_seq_len=4096` on BOTH `clean_full` and `loopstride`
     for `Ouro-2.6B-Thinking` (`matched_26b_ids_4096.json`) and `Qwen3-1.7B` (`matched_qwen17b_ids_4096.json`).
   - Guarantees ZERO sample-count filtering discrepancy between `CleanFull` and `LoopStride`!
2. `--mode compile_loopdiff_shard`:
   - Compiles `clean_full_v2.jsonl` multi-step traces using `compute_block_counterfactual_deltas` + `select_pruned_blocks_matched`,
     filtering to traces whose full prompt+rejected+EOS fits cleanly inside `max_seq_len=3584` (so `--no-trunc-rejected` drops 0 pairs!).
   - Produces per-problem exact length-matched `loopdiff` (`Δ4 <= tau` & largest `Δ1 - Δ4` + cumulative gap check) vs `shallow_r1` (`Δ1`-only).
3. `--mode merge_loopdiff`:
   - Merges shards into:
     * Pure Offline Matched Pair (`v5_loopdiff_off_dpo.jsonl` vs `v5_sgp_delta1_off_dpo.jsonl`) — 0% on-policy confound!
     * Shared On-Policy Matched Pair (`v5_loopdiff_direct_dpo.jsonl` vs `v5_sgp_delta1_direct_dpo.jsonl`) — 100% identical un-truncated on-policy rows!
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from loopstride.data_prep import INSTR_MATH
from loopstride.grading import read_jsonl, write_jsonl
from loopstride.onpolicy_v3 import annotate_spans
from loopstride.ouro_utils import (
    align_prompt_and_think_target,
    format_chat_prompt_clean,
    get_lm_head,
    load_model_and_tokenizer,
)
from loopstride.stride_compiler_v2 import (
    compute_block_counterfactual_deltas,
    select_pruned_blocks_matched,
    split_think_into_blocks,
)


def fits_sft_len(row: dict[str, Any], tok: Any, max_seq_len: int) -> bool:
    eos_str = tok.eos_token or "<|im_end|>"
    q = str(row["question"]).strip()
    ans = str(row["assistant_text"]).strip()
    if not ans.endswith(eos_str):
        ans = ans + eos_str
    p_raw = format_chat_prompt_clean(tok, q + "\n\n" + INSTR_MATH)
    p_str, ans = align_prompt_and_think_target(p_raw, ans)
    p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
    a_ids = tok(ans, add_special_tokens=False)["input_ids"]
    return len(a_ids) >= 4 and (len(p_ids) + len(a_ids) <= max_seq_len)


def run_match_sft_ids(base: Path) -> None:
    from transformers import AutoTokenizer
    from loopstride.train_sft import merge_shards_if_needed

    # 1. Ouro-2.6B exact matched IDs at max_seq_len=4096
    tok26 = AutoTokenizer.from_pretrained(
        "/data/ibu-bi-ai-share-disk/zk/project/ourloop/models/hf/Ouro-2.6B-Thinking", trust_remote_code=True
    )
    cf26 = read_jsonl(merge_shards_if_needed(base / "data" / "compiled_v2_26b" / "clean_full_v2_s01.jsonl"))
    ls26 = read_jsonl(merge_shards_if_needed(base / "data" / "compiled_v2_26b" / "loopstride_v2_s01.jsonl"))
    ids_cf26 = {str(r["id"]) for r in cf26 if fits_sft_len(r, tok26, 4096)}
    ids_ls26 = {str(r["id"]) for r in ls26 if fits_sft_len(r, tok26, 4096)}
    inter26 = sorted(ids_cf26 & ids_ls26)
    (base / "data" / "matched_26b_ids_4096.json").write_text(json.dumps(inter26, indent=2), encoding="utf-8")
    print(f"[match_sft_ids] 2.6B @4096: cleanfull_fit={len(ids_cf26)}/{len(cf26)}, stride_fit={len(ids_ls26)}/{len(ls26)} -> exact_matched={len(inter26)}", flush=True)

    # 2. Dense Qwen3-1.7B exact matched IDs at max_seq_len=4096
    tok_qw = AutoTokenizer.from_pretrained("/data/ibu-bi-ai-share-disk/zk/model/Qwen3-1.7B", trust_remote_code=True)
    cf14 = read_jsonl(merge_shards_if_needed(base / "data" / "compiled_v2_14b" / "clean_full_v2.jsonl"))
    ls14 = read_jsonl(merge_shards_if_needed(base / "data" / "compiled_v2_14b" / "loopstride_v2.jsonl"))
    ids_cf_qw = {str(r["id"]) for r in cf14 if fits_sft_len(r, tok_qw, 4096)}
    ids_ls_qw = {str(r["id"]) for r in ls14 if fits_sft_len(r, tok_qw, 4096)}
    inter_qw = sorted(ids_cf_qw & ids_ls_qw)
    (base / "data" / "matched_qwen17b_ids_4096.json").write_text(json.dumps(inter_qw, indent=2), encoding="utf-8")
    # 3. Ouro-1.4B exact matched IDs at max_seq_len=4096 (for Same-Backbone Ouro T=1 vs T=4 2x2 causal control!)
    tok14 = AutoTokenizer.from_pretrained(
        "/data/ibu-bi-ai-share-disk/zk/project/ourloop/models/hf/Ouro-1.4B-Thinking", trust_remote_code=True
    )
    ids_cf14 = {str(r["id"]) for r in cf14 if fits_sft_len(r, tok14, 4096)}
    ids_ls14 = {str(r["id"]) for r in ls14 if fits_sft_len(r, tok14, 4096)}
    inter14 = sorted(ids_cf14 & ids_ls14)
    (base / "data" / "matched_14b_ids_4096.json").write_text(json.dumps(inter14, indent=2), encoding="utf-8")
    print(f"[match_sft_ids] Ouro-1.4B @4096: cleanfull_fit={len(ids_cf14)}/{len(cf14)}, stride_fit={len(ids_ls14)}/{len(ls14)} -> exact_matched={len(inter14)}", flush=True)


def run_compile_loopdiff_shard(base: Path, shard_id: int, num_shards: int, target_per_shard: int = 850) -> None:
    import torch
    from loopstride.train_sft import merge_shards_if_needed

    ouro14 = "/data/ibu-bi-ai-share-disk/zk/project/ourloop/models/hf/Ouro-1.4B-Thinking"
    model, tok = load_model_and_tokenizer(ouro14, device="cuda", dtype=torch.bfloat16, total_ut_steps=4)
    model.eval()
    lm_head = get_lm_head(model)
    eos_str = tok.eos_token or "<|im_end|>"

    full_rows = read_jsonl(merge_shards_if_needed(base / "data" / "compiled_v2_14b" / "clean_full_v2.jsonl"))
    rng = random.Random(202605)
    rng.shuffle(full_rows)
    my_rows = [r for i, r in enumerate(full_rows) if i % num_shards == shard_id]

    ld_pairs: list[dict[str, Any]] = []
    r1_pairs: list[dict[str, Any]] = []

    for r in my_rows:
        full_txt = str(r["assistant_text"]).strip()
        if "</think>" not in full_txt or len(full_txt) < 350:
            continue
        q = str(r["question"]).strip()
        p_raw = format_chat_prompt_clean(tok, q + "\n\n" + INSTR_MATH)
        p_str, full_aligned = align_prompt_and_think_target(
            p_raw, full_txt if full_txt.endswith(eos_str) else (full_txt + eos_str)
        )
        p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
        f_ids = tok(full_aligned, add_special_tokens=False)["input_ids"]
        # Enforce full un-truncated fit inside max_seq_len=3584 so rejected NEVER loses EOS!
        if len(p_ids) > 896 or (len(p_ids) + len(f_ids) > 3560):
            continue

        think_body = full_txt.split("<think>", 1)[1].rsplit("</think>", 1)[0].strip()
        tail_part = full_txt.rsplit("</think>", 1)[1].strip()
        blocks = split_think_into_blocks(think_body)
        if len(blocks) < 6:
            continue

        prompt_open = p_raw if p_raw.rstrip().endswith("<think>") else (p_raw + "<think>\n")
        if not prompt_open.endswith("\n"):
            prompt_open = prompt_open + "\n"

        d1, d4, _, cum_fn = compute_block_counterfactual_deltas(model, lm_head, tok, prompt_open, blocks)
        sel = select_pruned_blocks_matched(blocks, d1, d4, cum_fn, target_char_ratio=0.52, tau4=0.28, tau_cum4=0.36)
        kept_ld = sel["loopdiff"]
        kept_r1 = sel["shallow_r1"]
        if len(kept_ld) >= len(blocks) - 1:
            continue

        ld_chosen = "<think>\n" + "\n\n".join(blocks[k] for k in kept_ld) + "\n</think>\n" + tail_part
        r1_chosen = "<think>\n" + "\n\n".join(blocks[k] for k in kept_r1) + "\n</think>\n" + tail_part
        if len(ld_chosen) > 0.82 * len(full_txt):
            continue

        prog_ld, anc_ld = annotate_spans(ld_chosen)
        pid = f"v5_cf_{r['id']}"
        ld_pairs.append({
            "id": pid,
            "source": "loopdiff_v5",
            "question": q,
            "answer": r["answer"],
            "chosen": ld_chosen,
            "rejected": full_txt,
            "prog_char_spans": prog_ld,
            "anchor_char_spans": anc_ld,
        })
        r1_pairs.append({
            "id": pid,
            "source": "sgp_delta1_v5",
            "question": q,
            "answer": r["answer"],
            "chosen": r1_chosen,
            "rejected": full_txt,
            "prog_char_spans": [],
            "anchor_char_spans": [],
        })
        if len(ld_pairs) % 100 == 0:
            print(f"[compile_v5 s{shard_id}] {len(ld_pairs)}/{target_per_shard} matched pairs...", flush=True)
        if len(ld_pairs) >= target_per_shard:
            break

    write_jsonl(base / "data" / f"v5_loopdiff.shard{shard_id}.jsonl", ld_pairs)
    write_jsonl(base / "data" / f"v5_sgp_delta1.shard{shard_id}.jsonl", r1_pairs)
    print(f"[compile_v5 s{shard_id}] done: {len(ld_pairs)} pairs!", flush=True)


def run_merge_loopdiff(base: Path) -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        "/data/ibu-bi-ai-share-disk/zk/project/ourloop/models/hf/Ouro-1.4B-Thinking", trust_remote_code=True
    )
    eos_str = tok.eos_token or "<|im_end|>"

    ld_off: list[dict[str, Any]] = []
    r1_off: list[dict[str, Any]] = []
    for s in sorted((base / "data").glob("v5_loopdiff.shard*.jsonl")):
        ld_off.extend(read_jsonl(s))
    for s in sorted((base / "data").glob("v5_sgp_delta1.shard*.jsonl")):
        r1_off.extend(read_jsonl(s))

    assert [x["id"] for x in ld_off] == [x["id"] for x in r1_off], "Shard ID order mismatch!"

    # Save Pure Offline Matched Datasets (0% on-policy!)
    rng = random.Random(42)
    perm = list(range(len(ld_off)))
    rng.shuffle(perm)
    ld_off_shuf = [ld_off[i] for i in perm]
    r1_off_shuf = [r1_off[i] for i in perm]
    write_jsonl(base / "data" / "v5_loopdiff_off_dpo.jsonl", ld_off_shuf)
    write_jsonl(base / "data" / "v5_sgp_delta1_off_dpo.jsonl", r1_off_shuf)

    # Filter shared on-policy pairs strictly to un-truncated (both chosen & rejected <= 3584 tokens!)
    v3_all = read_jsonl(base / "data" / "v3_onpolicy_dpo.jsonl")
    clean_onpol: list[dict[str, Any]] = []
    for idx_r, r in enumerate(v3_all):
        if str(r["id"]).startswith("cf_mid_"):
            continue
        q = str(r["question"]).strip()
        p_raw = format_chat_prompt_clean(tok, q + "\n\n" + INSTR_MATH)
        c_txt = str(r["chosen"]).strip()
        n_txt = str(r["rejected"]).strip()
        p_s, c_al = align_prompt_and_think_target(p_raw, c_txt if c_txt.endswith(eos_str) else (c_txt + eos_str))
        _, n_al = align_prompt_and_think_target(p_raw, n_txt if n_txt.endswith(eos_str) else (n_txt + eos_str))
        pl = len(tok(p_s, add_special_tokens=False)["input_ids"])
        cl = len(tok(c_al, add_special_tokens=False)["input_ids"])
        nl = len(tok(n_al, add_special_tokens=False)["input_ids"])
        if pl <= 896 and (pl + cl <= 3560) and (pl + nl <= 3560):
            # Re-annotate spans cleanly with updated non-prose-fallback annotate_spans
            ps, ans = annotate_spans(c_txt)
            clean_onpol.append({**r, "id": f"{r['id']}_u{idx_r}", "prog_char_spans": ps, "anchor_char_spans": ans})

    ld_dir = ld_off + clean_onpol
    r1_dir = r1_off + [{**x, "prog_char_spans": [], "anchor_char_spans": []} for x in clean_onpol]
    perm2 = list(range(len(ld_dir)))
    random.Random(42).shuffle(perm2)
    write_jsonl(base / "data" / "v5_loopdiff_direct_dpo.jsonl", [ld_dir[i] for i in perm2])
    write_jsonl(base / "data" / "v5_sgp_delta1_direct_dpo.jsonl", [r1_dir[i] for i in perm2])

    stats = {
        "offline_pairs_exact_matched": len(ld_off),
        "clean_untruncated_onpolicy_pairs": len(clean_onpol),
        "direct_total_pairs_exact_matched": len(ld_dir),
        "offline_loopdiff_avg_chosen_chars": round(sum(len(x["chosen"]) for x in ld_off) / max(1, len(ld_off)), 1),
        "offline_sgp_delta1_avg_chosen_chars": round(sum(len(x["chosen"]) for x in r1_off) / max(1, len(r1_off)), 1),
        "offline_avg_rejected_chars": round(sum(len(x["rejected"]) for x in ld_off) / max(1, len(ld_off)), 1),
    }
    (base / "data" / "v5_matched_data_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("[merge_v5]", json.dumps(stats, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("match_sft_ids", "compile_loopdiff_shard", "merge_loopdiff"), required=True)
    ap.add_argument("--base-dir", default="/data/ibu-bi-ai-share-disk/zk/project/loopstride")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=2)
    ap.add_argument("--target-per-shard", type=int, default=800)
    args = ap.parse_args()

    base = Path(args.base_dir)
    if args.mode == "match_sft_ids":
        run_match_sft_ids(base)
    elif args.mode == "compile_loopdiff_shard":
        run_compile_loopdiff_shard(base, args.shard_id, args.num_shards, args.target_per_shard)
    else:
        run_merge_loopdiff(base)


if __name__ == "__main__":
    main()
