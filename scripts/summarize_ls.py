#!/usr/bin/env python3
"""Live Markdown Summary Generator for LoopStride (/zk/project/loopstride/reports/SUMMARY_LOOPSTRIDE.md)."""
from __future__ import annotations

import argparse
import datetime
import glob
import json
from pathlib import Path

CST = datetime.timezone(datetime.timedelta(hours=8))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default="/data/ibu-bi-ai-share-disk/zk/project/loopstride")
    ap.add_argument("--queue-name", default="queue_v2")
    ap.add_argument("--evals-name", default="evals_v2")
    ap.add_argument("--out-name", default="SUMMARY_LOOPSTRIDE_V2.md")
    args = ap.parse_args()

    bdir = Path(args.base_dir)
    qdir = bdir / args.queue_name
    rdir = bdir / "reports"
    rdir.mkdir(parents=True, exist_ok=True)

    pending = sorted(p.stem for p in (qdir / "pending").glob("*.json")) if (qdir / "pending").exists() else []
    done = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (qdir / "done").glob("*.json")} if (qdir / "done").exists() else {}
    failed = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in (qdir / "failed").glob("*.json")} if (qdir / "failed").exists() else {}
    claimed = sorted(p.name for p in (qdir / "claims").iterdir() if p.is_dir()) if (qdir / "claims").exists() else []
    running = [c for c in claimed if c not in done and c not in failed]

    lines = [
        "# LoopStride Live Experiment Dashboard",
        "",
        f"- **Updated**: `{datetime.datetime.now(CST).strftime('%Y-%m-%d %H:%M:%S CST')}`",
        f"- **Queue Progress**: **{len(done)} Done** / **{len(running)} Running** / **{len(pending) - len(done) - len(failed) - len(running)} Waiting** / **{len(failed)} Failed** (Total: {len(pending)})",
        "",
    ]

    # Active workers
    w_files = sorted((qdir / "workers").glob("*.json")) if (qdir / "workers").exists() else []
    if w_files:
        lines.extend(["## 1. Active 4x L20 GPU Workers", "", "| Slot | Active Job | Elapsed (min) | Last Heartbeat |", "| :--- | :--- | ---: | :--- |"])
        for wf in w_files:
            try:
                w = json.loads(wf.read_text(encoding="utf-8"))
                lines.append(
                    f"| `{w.get('worker')}:gpu{w.get('gpu')}` | `{w.get('active_job', 'idle/polling')}` | "
                    f"{w.get('elapsed_min', '-')} | `{w.get('heartbeat', '')}` |"
                )
            except Exception:
                pass
        lines.append("")

    # Stage 0 Diagnostic Summary if ready
    s0_json = rdir / "stage0_phase_diagram.json"
    if s0_json.exists():
        s0 = json.loads(s0_json.read_text(encoding="utf-8"))
        lines.extend(["## 2. Stage 0 Zero-Training Diagnostic (Loop Starvation & k-Step Phase Diagram)", ""])
        lines.extend([
            "| Model | r2==r4 Agree | Starved (`ΔNLL<0.05`) | r2 Acc | r3 Acc | r4 Acc | r6 Acc | r3✓→r4✗ Flip | r4✓→r6✗ Flip |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for st in s0.get("starvation_audits", []):
            acc = st["next_tok_acc_by_loop_pct"]
            r6_k = [k for k in acc if k not in ("r2", "r3", "r4")][-1]
            lines.append(
                f"| `{st['model']}` | **{st['top1_agree_r2_vs_r4_pct']}%** | **{st['starved_tokens_pct_gain_lt_005']}%** | "
                f"{acc['r2']}% | {acc['r3']}% | {acc['r4']}% | {acc[r6_k]}% | "
                f"{st['flip_r3_right_to_r4_wrong_pct']}% | {st['flip_r4_right_to_r6_wrong_pct']}% |"
            )
        lines.extend([
            "",
            "| Model (Loop) | k=0 (No Skip) | k=1 Skipped | k=2 Skipped | k=3 Skipped | k=5 Skipped |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for pm in s0.get("phase_models", []):
            lks = [f"r{r+1}" for r in range(pm["num_loops"])] if pm["is_ouro"] else ["r1"]
            for lk in lks:
                cells = [f"`{pm['model']} ({lk})`"]
                for k in ("0", "1", "2", "3", "5"):
                    c = pm["by_skip"].get(k, {}).get(lk)
                    cells.append(f"{c['rhs_token_acc_pct']:.1f}%" if c else "-")
                lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    # Compiler Compression Stats
    comp_stats = sorted((bdir / "data").glob("compiled_*/compile_stats_shard0.json"))
    if comp_stats:
        lines.extend(["## 3. Stride Compiler Compression Statistics (Sample Shard 0)", "", "| Dataset Variant | Count | Orig Steps | Kept Steps | Step Retention | Avg Chars |", "| :--- | ---: | ---: | ---: | ---: | ---: |"])
        for cs in comp_stats:
            tag = cs.parent.name
            d = json.loads(cs.read_text(encoding="utf-8"))
            for k, v in d.items():
                lines.append(
                    f"| `{tag}/{k}` | {v['count']} | {v['avg_orig_steps']} | **{v['avg_kept_steps']}** | "
                    f"**{v['step_retention_pct']}%** | {v['avg_chars']} |"
                )
        lines.append("")

    # Benchmark Results Table
    eval_summaries = sorted((bdir / args.evals_name).glob("*/*.summary.json")) if (bdir / args.evals_name).exists() else []
    if eval_summaries:
        rows = []
        for sp in eval_summaries:
            try:
                rows.append(json.loads(sp.read_text(encoding="utf-8")))
            except Exception:
                pass
        rows.sort(key=lambda r: (r["bench"], r["model"], r["ut_steps"]))
        lines.extend([
            "## 4. Benchmark Evaluation Results (Accuracy, Token Compression, & Budget Curves)",
            "",
            "| Bench | Model | Loops (Avg) | N | Acc (%) | Maj@K | Avg Toks | Tok-Loops | Trunc% | Acc@1K | Acc@2K | Acc@4K | Wall(s) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for r in rows:
            bc = r.get("budget_curve", {})
            maj = f"{r['maj_at_k_pct']:.2f}%" if "maj_at_k_pct" in r else "-"
            lines.append(
                f"| `{r['bench']}` | `{r['model']}` | {r['ut_steps']} ({r['avg_loops_per_token']:.2f}) | "
                f"{r['samples_per_question']} | **{r['accuracy_pct']:.2f}%** | {maj} | "
                f"**{r['mean_output_tokens']:.0f}** | {r['mean_token_loops']:.0f} | {r['truncation_rate_pct']:.1f}% | "
                f"{bc.get('acc@1024', '-')}% | {bc.get('acc@2048', '-')}% | {bc.get('acc@4096', '-')}% | {r['wall_seconds']:.0f} |"
            )
        lines.append("")

    if failed:
        lines.extend(["## 5. Failed Jobs", ""])
        for fn, meta in sorted(failed.items()):
            lines.append(f"- `{fn}` on `{meta.get('worker')}:gpu{meta.get('gpu')}` (rc={meta.get('rc')}, {meta.get('reason', '')})")
        lines.append("")

    (rdir / args.out_name).write_text("\n".join(lines), encoding="utf-8")
    (rdir / "SUMMARY_LOOPSTRIDE.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
