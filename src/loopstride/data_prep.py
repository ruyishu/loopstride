"""Prepare standardized evaluation benchmarks and zero-leakage verified math training pool."""
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path
from typing import Any

from .grading import extract_last_boxed, read_jsonl, verify_math_answer, write_jsonl

INSTR_MATH = "Please reason step by step, and put your final answer inside \\boxed{}."


def _norm_q(text: str) -> str:
    s = text.lower()
    s = s.replace(INSTR_MATH.lower(), "")
    s = re.sub(r"\s+", "", s)
    return s[:240]


def prepare_eval_benchmarks(out_eval_dir: Path) -> set[str]:
    out_eval_dir.mkdir(parents=True, exist_ok=True)
    test_fingerprints: set[str] = set()

    # 1. MATH-500 and GSM8K from dense-to-loop/data/v3
    for name, src in [
        ("math500", "/data/ibu-bi-ai-share-disk/zk/project/dense-to-loop/data/v3/math500.jsonl"),
        ("gsm8k", "/data/ibu-bi-ai-share-disk/zk/project/dense-to-loop/data/v3/gsm8k.jsonl"),
    ]:
        p = Path(src)
        if p.exists():
            rows = read_jsonl(p)
            clean_rows: list[dict[str, Any]] = []
            for i, r in enumerate(rows):
                q = str(r.get("question") or r.get("prompt") or "").strip()
                q_clean = q.replace(INSTR_MATH, "").strip()
                ans = str(r["answer"]).strip()
                test_fingerprints.add(_norm_q(q_clean))
                clean_rows.append({
                    "id": str(r.get("id", f"{name}-{i}")),
                    "bench": name,
                    "kind": "math",
                    "question": q_clean,
                    "answer": ans,
                })
            write_jsonl(out_eval_dir / f"{name}.jsonl", clean_rows)
            print(f"[eval] prepared {name}: {len(clean_rows)} items")

    # 2. AIME24, AIME25, OlympiadBench, BeyondAIME, GPQA-Diamond from ourloop/data/eval
    ourloop_eval = Path("/data/ibu-bi-ai-share-disk/zk/project/ourloop/data/eval")
    for name, fname, cap in [
        ("aime24", "aime24.jsonl", 0),
        ("aime25", "aime25.jsonl", 0),
        ("olympiadbench", "olympiadbench_to_en.jsonl", 300),
        ("beyondaime", "beyondaime.jsonl", 100),
        ("gpqa_diamond", "gpqa_diamond.jsonl", 198),
    ]:
        src_p = ourloop_eval / fname
        if src_p.exists():
            rows = read_jsonl(src_p)
            if cap > 0:
                rows = rows[:cap]
            clean_rows = []
            for i, r in enumerate(rows):
                q = str(r["question"]).strip()
                ans = str(r["answer"]).strip()
                kind = str(r.get("kind", "math"))
                test_fingerprints.add(_norm_q(q))
                clean_rows.append({
                    "id": str(r.get("id", f"{name}-{i}")),
                    "bench": name,
                    "kind": kind,
                    "question": q,
                    "answer": ans,
                })
            write_jsonl(out_eval_dir / f"{name}.jsonl", clean_rows)
            print(f"[eval] prepared {name}: {len(clean_rows)} items")

    return test_fingerprints


def prepare_training_pool(out_path: Path, test_fingerprints: set[str], max_items: int = 8000) -> None:
    pool: list[dict[str, Any]] = []
    seen_q: set[str] = set()

    # Source 1: Official MATH training split (parquet in HF cache, ~7,500 competition problems across Levels 1-5)
    parquet_matches = glob.glob(
        "/data/ibu-bi-ai-share-disk/.cache/huggingface/hub/datasets--DigitalLearningGmbH--MATH-lighteval/snapshots/*/*/train-*.parquet"
    )
    if parquet_matches:
        try:
            import pandas as pd
            df = pd.read_parquet(parquet_matches[0])
            # Prioritize Level 2-5 multi-step derivations first, then Level 1
            records = df.to_dict("records")
            records.sort(key=lambda x: (0 if str(x.get("level", "")).endswith(("3", "4", "5", "2")) else 1))
            for idx, r in enumerate(records):
                q = str(r.get("problem", "")).strip()
                sol = str(r.get("solution", "")).strip()
                ans = extract_last_boxed(sol)
                if not q or not sol or ans is None:
                    continue
                fp = _norm_q(q)
                if fp in test_fingerprints or fp in seen_q:
                    continue
                seen_q.add(fp)
                pool.append({
                    "id": f"math_train-{idx}",
                    "source": "math_lighteval_train",
                    "level": str(r.get("level", "")),
                    "type": str(r.get("type", "")),
                    "question": q,
                    "raw_solution": sol,
                    "answer": ans,
                })
                if len(pool) >= int(max_items * 0.65):
                    break
            print(f"[train_pool] added {len(pool)} from MATH-lighteval train")
        except Exception as e:
            print(f"[warn] failed reading MATH parquet: {e}")

    # Source 2: Verified verbose <think> trajectories from v4_think8k/train_resp.jsonl
    v4_path = Path("/data/ibu-bi-ai-share-disk/zk/project/dense-to-loop/data/v4_think8k/train_resp.jsonl")
    if v4_path.exists():
        added_v4 = 0
        for r in read_jsonl(v4_path):
            if not r.get("ended", False):
                continue
            q = str(r.get("prompt", "")).replace(INSTR_MATH, "").strip()
            resp = str(r.get("response", "")).strip()
            ans = extract_last_boxed(resp)
            if not q or not resp or ans is None:
                continue
            fp = _norm_q(q)
            if fp in test_fingerprints or fp in seen_q:
                continue
            seen_q.add(fp)
            pool.append({
                "id": str(r.get("id", f"v4-{added_v4}")),
                "source": "v4_think8k",
                "question": q,
                "raw_solution": resp,
                "answer": ans,
            })
            added_v4 += 1
            if len(pool) >= max_items:
                break
        print(f"[train_pool] added {added_v4} from v4_think8k (total={len(pool)})")

    write_jsonl(out_path, pool)
    print(f"[train_pool] saved {len(pool)} verified zero-leakage items -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-dir", default="/data/ibu-bi-ai-share-disk/zk/project/loopstride")
    ap.add_argument("--max-train", type=int, default=8000)
    args = ap.parse_args()

    pdir = Path(args.project_dir)
    eval_dir = pdir / "data" / "eval"
    fps = prepare_eval_benchmarks(eval_dir)
    prepare_training_pool(pdir / "data" / "raw_train_pool.jsonl", fps, max_items=args.max_train)


if __name__ == "__main__":
    main()
