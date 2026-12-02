"""Build LoopStride-v2 Native <think> Reasoning Pool (Zero Alien Template Shock):
1. Extracts verified, complete natural <think>...</think> trajectories from OpenR1-Math-220k & v4_think8k
   (strictly decontaminated against all evaluation benchmarks).
2. Generates pure on-policy Ouro-1.4B-Thinking native <think> verified trajectories across 4 GPUs.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import time
from pathlib import Path
from typing import Any

from .data_prep import INSTR_MATH, _norm_q
from .grading import extract_last_boxed, read_jsonl, verify_math_answer, write_jsonl


def load_eval_fingerprints(eval_dir: Path) -> set[str]:
    fps: set[str] = set()
    for jf in eval_dir.glob("*.jsonl"):
        for r in read_jsonl(jf):
            fps.add(_norm_q(str(r.get("question", ""))))
    return fps


def _clean_think_response(resp: str, gold_ans: str) -> str | None:
    s = resp.strip()
    if "<think>" not in s or "</think>" not in s:
        return None
    think_part = s.split("<think>", 1)[1].rsplit("</think>", 1)[0].strip()
    tail_part = s.rsplit("</think>", 1)[1].strip()
    if len(think_part) < 120 or len(think_part) > 11000:
        return None
    boxed = extract_last_boxed(tail_part) or extract_last_boxed(s)
    if boxed is None:
        return None
    if "\\boxed{" not in tail_part:
        tail_part = (tail_part + f"\n\nFinal Answer: \\boxed{{{boxed}}}").strip()
    return f"<think>\n{think_part}\n</think>\n{tail_part}"


def build_offpolicy_pool(eval_fps: set[str], out_path: Path, target_count: int = 4600) -> list[dict[str, Any]]:
    pool: list[dict[str, Any]] = []
    seen: set[str] = set()

    # 1. OpenR1-Math-220k parquet shards (verified Competition & Olympiad <think> traces!)
    parquets = sorted(glob.glob("/data/ibu-bi-ai-share-disk/zk/data/sft_public/open-r1__OpenR1-Math-220k/all/*.parquet"))
    if parquets:
        import pandas as pd
        for pq in parquets:
            df = pd.read_parquet(pq)
            for idx, r in enumerate(df.to_dict("records")):
                q = str(r.get("problem", "")).strip()
                ans = str(r.get("answer", "")).strip()
                if not q or not ans:
                    continue
                fp = _norm_q(q)
                if fp in eval_fps or fp in seen:
                    continue

                gens = r.get("generations")
                verifs = r.get("correctness_math_verify")
                comps = r.get("is_reasoning_complete")
                if gens is None or len(gens) == 0:
                    continue

                valid_cands: list[str] = []
                for g_i, g_txt in enumerate(gens):
                    ok_v = bool(verifs[g_i]) if (verifs is not None and g_i < len(verifs) and verifs[g_i] is not None) else False
                    ok_c = bool(comps[g_i]) if (comps is not None and g_i < len(comps) and comps[g_i] is not None) else True
                    if not (ok_v and ok_c):
                        continue
                    cleaned = _clean_think_response(str(g_txt), ans)
                    if cleaned is not None and 600 <= len(cleaned) <= 9500:
                        valid_cands.append(cleaned)

                if not valid_cands:
                    continue
                # Pick shortest verified complete <think> trace among candidates
                valid_cands.sort(key=len)
                chosen = valid_cands[0]
                seen.add(fp)
                pool.append({
                    "id": f"openr1-{len(pool)}",
                    "source": str(r.get("source", "openr1")),
                    "question": q,
                    "answer": ans,
                    "raw_think_response": chosen,
                })
                if len(pool) >= int(target_count * 0.70):
                    break
            if len(pool) >= int(target_count * 0.70):
                break
    print(f"[v2_pool] collected {len(pool)} verified traces from OpenR1-Math")

    # 2. v4_think8k verified traces
    v4_p = Path("/data/ibu-bi-ai-share-disk/zk/project/dense-to-loop/data/v4_think8k/train_resp.jsonl")
    if v4_p.exists():
        for idx, r in enumerate(read_jsonl(v4_p)):
            if not r.get("ended", False):
                continue
            q = str(r.get("prompt", "")).replace(INSTR_MATH, "").strip()
            resp = str(r.get("response", "")).strip()
            ans = extract_last_boxed(resp)
            if not q or not ans:
                continue
            fp = _norm_q(q)
            if fp in eval_fps or fp in seen:
                continue
            cleaned = _clean_think_response(resp, ans)
            if cleaned is None or len(cleaned) > 9500:
                continue
            seen.add(fp)
            pool.append({
                "id": str(r.get("id", f"v4-{idx}")),
                "source": "v4_think8k",
                "question": q,
                "answer": ans,
                "raw_think_response": cleaned,
            })
            if len(pool) >= target_count:
                break

    write_jsonl(out_path, pool)
    print(f"[v2_pool] total off-policy verified <think> traces saved: {len(pool)} -> {out_path}")
    return pool


def run_onpolicy_ouro_shard(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    raw_pool = read_jsonl(args.prompts_file)
    # Pick slice not overlapping or diverse math problems
    cands = [r for i, r in enumerate(raw_pool[:1200]) if i % args.num_shards == args.shard_id][: args.per_shard]
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    llm = LLM(
        model=args.model,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.88,
    )
    sp = SamplingParams(n=2, temperature=0.7, top_p=0.95, max_tokens=2800, skip_special_tokens=False)

    prompts = []
    for r in cands:
        msgs = [{"role": "user", "content": str(r["question"]).strip() + "\n\n" + INSTR_MATH}]
        prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

    t0 = time.time()
    outs = llm.generate(prompts, sp)
    kept: list[dict[str, Any]] = []
    for r, out in zip(cands, outs):
        gold = str(r["answer"]).strip()
        good: list[str] = []
        for comp in out.outputs:
            txt = comp.text.strip()
            if not txt.startswith("<think>"):
                txt = "<think>\n" + txt
            if "</think>" in txt and verify_math_answer(txt, gold):
                cleaned = _clean_think_response(txt, gold)
                if cleaned is not None:
                    good.append(cleaned)
        if good:
            good.sort(key=len)
            kept.append({
                "id": f"ouro_onpol_s{args.shard_id}_{len(kept)}",
                "source": "ouro_onpolicy",
                "question": r["question"],
                "answer": gold,
                "raw_think_response": good[0],
            })

    write_jsonl(args.output, kept)
    print(f"[onpolicy shard {args.shard_id}] solved {len(kept)}/{len(cands)} in {time.time()-t0:.1f}s -> {args.output}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("pool", "onpolicy_shard"), required=True)
    ap.add_argument("--project-dir", default="/data/ibu-bi-ai-share-disk/zk/project/loopstride")
    ap.add_argument("--target-count", type=int, default=4600)
    ap.add_argument("--prompts-file", default="/data/ibu-bi-ai-share-disk/zk/project/loopstride/data/raw_train_pool.jsonl")
    ap.add_argument("--model", default="/data/ibu-bi-ai-share-disk/zk/project/ourloop/models/hf/Ouro-1.4B-Thinking")
    ap.add_argument("--output", default="")
    ap.add_argument("--num-shards", type=int, default=4)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--per-shard", type=int, default=160)
    args = ap.parse_args()

    pdir = Path(args.project_dir)
    if args.mode == "pool":
        fps = load_eval_fingerprints(pdir / "data" / "eval")
        build_offpolicy_pool(fps, pdir / "data" / "v2_offpolicy_pool.jsonl", target_count=args.target_count)
    else:
        run_onpolicy_ouro_shard(args)


if __name__ == "__main__":
    main()
