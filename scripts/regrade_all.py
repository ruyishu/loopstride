#!/usr/bin/env python3
"""Strict Post-</think> `math_verify` Re-Grader & Paired Bootstrap (10,000 resamples) + Exact McNemar Generator."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from loopstride.eval_runner import compute_summary, grade_item
from loopstride.grading import paired_bootstrap_ci, read_jsonl, write_jsonl


def regrade_single_jsonl(jsonl_path: Path, eval_kinds: dict[str, str], wall_sec_override: float | None = None) -> dict[str, Any]:
    rows = read_jsonl(jsonl_path)
    sum_path = jsonl_path.with_suffix(".summary.json")
    raw_backup = jsonl_path.with_suffix(".raw_summary.json")

    old_sum: dict[str, Any] = {}
    if sum_path.exists():
        old_sum = json.loads(sum_path.read_text(encoding="utf-8"))
        if not raw_backup.exists():
            raw_backup.write_text(json.dumps(old_sum, indent=2), encoding="utf-8")

    bench = old_sum.get("bench") or jsonl_path.stem.split("_T")[0]
    model_name = old_sum.get("model") or jsonl_path.parent.name
    ut_steps = int(old_sum.get("ut_steps", 4))
    n_samples = int(old_sum.get("samples_per_question", 1))
    wall_sec = wall_sec_override if wall_sec_override is not None else float(old_sum.get("wall_seconds", 0.0))
    avg_lp = float(old_sum.get("avg_loops_per_token", float(ut_steps)))

    max_new = 6144
    for part in jsonl_path.stem.split("_"):
        if part.startswith("B") and part[1:].isdigit():
            max_new = int(part[1:])
        elif part.startswith("N") and part[1:].isdigit():
            n_samples = int(part[1:])
        elif part.startswith("T") and part[1:].isdigit():
            ut_steps = int(part[1:])
            if "exit" not in model_name:
                avg_lp = float(ut_steps)

    for r in rows:
        qid = str(r.get("id", ""))
        kind = eval_kinds.get(qid, "mcq" if "gpqa" in bench else "math")
        r["correct"] = grade_item(str(r.get("response", "")), str(r.get("answer", "")), kind, truncated=bool(r.get("truncated", False)))

    write_jsonl(jsonl_path, rows)
    new_sum = compute_summary(rows, model_name, bench, ut_steps, n_samples, max_new, wall_sec, avg_loops_per_tok=avg_lp)
    for extra_k in ("gate_selected_depth_mean", "hf_exit_note"):
        if extra_k in old_sum:
            new_sum[extra_k] = old_sum[extra_k]
    new_sum["strict_math_verify"] = True
    sum_path.write_text(json.dumps(new_sum, indent=2), encoding="utf-8")
    return new_sum


def per_question_scores(jsonl_path: Path, budget: int | None = None) -> dict[str, float]:
    rows = read_jsonl(jsonl_path)
    by_q: dict[str, list[float]] = {}
    for r in rows:
        ok = bool(r["correct"]) and (budget is None or int(r["output_tokens"]) <= budget)
        by_q.setdefault(str(r["id"]), []).append(1.0 if ok else 0.0)
    return {qid: sum(vals) / len(vals) for qid, vals in by_q.items()}


def pick_primary_jsonl(model_dir: Path, bench: str) -> Path | None:
    cands = (
        [p for p in sorted(model_dir.glob(f"{bench}_T*_B16384_*.jsonl")) if ".shard" not in p.name]
        or [p for p in sorted(model_dir.glob(f"{bench}_T*_B6144_*.jsonl")) if ".shard" not in p.name]
        or [p for p in sorted(model_dir.glob(f"{bench}*.jsonl")) if ".shard" not in p.name]
    )
    return cands[0] if cands else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default="/data/ibu-bi-ai-share-disk/zk/project/loopstride")
    ap.add_argument("--only-file", default="")
    ap.add_argument("--wall-sec", type=float, default=-1.0)
    args = ap.parse_args()

    base = Path(args.base_dir)
    eval_kinds: dict[str, str] = {}
    eval_data = base / "data" / "eval"
    if eval_data.exists():
        for jf in eval_data.glob("*.jsonl"):
            for r in read_jsonl(jf):
                eval_kinds[str(r["id"])] = str(r.get("kind", "math"))

    if args.only_file:
        ws = args.wall_sec if args.wall_sec >= 0 else None
        regrade_single_jsonl(Path(args.only_file), eval_kinds, wall_sec_override=ws)
        return

    evals_dir = base / "evals_v2"
    count = 0
    for mdir in sorted(evals_dir.iterdir()):
        if not mdir.is_dir() or mdir.name.startswith("_"):
            continue
        for jf in sorted(mdir.glob("*.jsonl")):
            if ".shard" in jf.name:
                continue
            s = regrade_single_jsonl(jf, eval_kinds)
            count += 1
            print(f"[regrade] {mdir.name}/{jf.name} -> strict acc={s['accuracy_pct']}% (maj={s.get('maj_at_k_pct','-')})", flush=True)

    key_pairs = [
        ("math500", "base_ouro14b_v2_T4", "loopstride_v3_fixed_14b_T4", None),
        ("math500", "base_ouro14b_v2_T4", "loopstride_direct_14b_T4", None),
        ("math500", "base_ouro14b_v2_T4", "loopstride_direct_14b_T4", 2048),
        ("math500", "pure_sgpcot_r1_14b_T4", "loopstride_direct_14b_T4", None),
        ("math500", "pure_sgpcot_r1_14b_T6", "loopstride_direct_14b_T6", None),
        ("math500", "sgpcot_r1_14b_T4", "loopstride_direct_14b_T4", None),
        ("math500", "sgpcot_r1_14b_T6", "loopstride_direct_14b_T6", None),
        ("math500", "sgp_delta1_off_14b_T4", "loopdiff_off_14b_T4", None),
        ("math500", "sgp_delta1_off_14b_T6", "loopdiff_off_14b_T6", None),
        ("math500", "sgp_delta1_direct_14b_T4", "loopdiff_direct_14b_T4", None),
        ("math500", "sgp_delta1_direct_14b_T6", "loopdiff_direct_14b_T6", None),
        ("math500", "overfold_ouro14b_v2_T4", "loopstride_direct_14b_T4", None),
        ("math500", "tokenskip_ouro14b_v2_T4", "loopstride_direct_14b_T4", None),
        ("math500", "cleanfull_ouro14b_v2_T4", "loopstride_direct_14b_T4", None),
        ("math500", "base_ouro14b_v2_T6", "loopstride_direct_14b_T6", None),
        ("math500", "dense_qwen17b_cleanfull_matched_T1", "dense_qwen17b_stride_matched_T1", None),
        ("gsm8k", "dense_qwen17b_cleanfull_matched_T1", "dense_qwen17b_stride_matched_T1", None),
        ("math500", "base_ouro26b_v2_T4", "loopstride_v2_26b_T4", None),
        ("math500", "cleanfull_ouro26b_v2_T4", "loopstride_v2_26b_T4", None),
        ("math500", "cleanfull_ouro26b_matched_T4", "loopstride_ouro26b_matched_T4", None),
        ("math500", "cleanfull_ouro26b_matched_T4", "loopstride_ouro26b_matched_T4", 2048),
        ("gsm8k", "cleanfull_ouro26b_matched_T4", "loopstride_ouro26b_matched_T4", None),
        ("aime24", "cleanfull_ouro26b_matched_T4", "loopstride_ouro26b_matched_T4", None),
        ("aime25", "cleanfull_ouro26b_matched_T4", "loopstride_ouro26b_matched_T4", None),
        ("gpqa_diamond", "gpqa_base_14b_T4", "gpqa_direct_14b_T4", None),
    ]
    ci_lines = [
        f"# Strict `math_verify` Re-Graded Paired Bootstrap (B=10,000) & Exact McNemar Tests (`{count}` files)\n",
        "| Benchmark | N | Budget | Baseline (A) | Candidate (B) | Acc A | Acc B | Δ (B - A) | 95% CI | `p_boot` (Phipson-Smyth) | `p_McNemar` (+B/-A) |",
        "| :--- | ---: | :--- | :--- | :--- | ---: | ---: | ---: | :--- | ---: | :--- |",
    ]
    for bench, ma, mb, bgt in key_pairs:
        if not ((evals_dir / ma).exists() and (evals_dir / mb).exists()):
            continue
        fa = pick_primary_jsonl(evals_dir / ma, bench)
        fb = pick_primary_jsonl(evals_dir / mb, bench)
        if not (fa and fb):
            continue
        sa = per_question_scores(fa, budget=bgt)
        sb = per_question_scores(fb, budget=bgt)
        assert set(sa.keys()) == set(sb.keys()), f"Question ID mismatch between {fa} ({len(sa)}) and {fb} ({len(sb)})!"
        common = sorted(sa.keys())
        res = paired_bootstrap_ci([sa[k] for k in common], [sb[k] for k in common], n_boot=10000)
        b_lbl = f"@{bgt}" if bgt else "Full (6144)"
        ci_str = f"[{100*res['ci95'][0]:+.2f}, {100*res['ci95'][1]:+.2f}] pp"
        mcn_str = (
            f"`{res['p_mcnemar']:.4f}` (+{res['b_only_wins']}/-{res['a_only_wins']})"
            if res["p_mcnemar"] is not None
            else "n/a (multi-sample)"
        )
        ci_lines.append(
            f"| `{bench}` | {len(common)} | {b_lbl} | `{ma}` | `{mb}` | {100*res['mean_a']:.2f}% | **{100*res['mean_b']:.2f}%** | "
            f"**{100*res['delta_b_minus_a']:+.2f} pp** | `{ci_str}` | `{res['p_boot']:.4f}` | {mcn_str} |"
        )

    rep = base / "reports" / "STRICT_MAIN_TABLES_AND_CI.md"
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text("\n".join(ci_lines), encoding="utf-8")
    print("\n".join(ci_lines), flush=True)


if __name__ == "__main__":
    main()
