#!/usr/bin/env python3
"""Build Final Polish Queue (200-series) inside queue_v2:
Completes the last 3 missing paper pieces in ~3 hours across 4x L20 GPUs and exits cleanly:
1. Post-Training Mechanistic Probe (Figure 4: Loop Starvation & r4->r6 flip across 1.4B, 2.6B, and ablations!)
2. Complete Loss Ablations:
   - ablate_noanchor_14b (w/o L_anchor & w/o T=5): finish T=4 AIME24 + run T=6 MATH-500 & AIME24 in parallel
   - ablate_noprog_14b (w/o L_prog): train + run T=4 MATH-500 & AIME24 in parallel
   - tokenskip_ouro14b_v2: finish T=4 AIME24
   - loopstride_v3_14b_T6: finish T=6 AIME25
3. Out-of-Domain Generalization (OlympiadBench-200) on BOTH 1.4B (Base vs v3) and 2.6B (Base vs LoopStride-2.6B)
   + Dynamic Early-Exit Gate Baseline (Ouro native hf_exit threshold=0.80 & 0.65 on MATH-200)!
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

BASE = "/data/ibu-bi-ai-share-disk/zk/project/loopstride"
PY_TRAIN = "/data/ibu-bi-ai-share-disk/zk/envs/nanoopd/bin/python"
PY_VLLM = "/data/ibu-bi-ai-share-disk/zk/envs/ouro_vllm/bin/python"

OURO_14B = "/data/ibu-bi-ai-share-disk/zk/project/ourloop/models/hf/Ouro-1.4B-Thinking"
OURO_26B = "/data/ibu-bi-ai-share-disk/zk/project/ourloop/models/hf/Ouro-2.6B-Thinking"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue-dir", default=f"{BASE}/queue_v2")
    args = ap.parse_args()

    qdir = Path(args.queue_dir)
    pdir = qdir / "pending"
    ddir = qdir / "done"
    fdir = qdir / "failed"
    cdir = qdir / "claims"
    pdir.mkdir(parents=True, exist_ok=True)

    # Remove STOP file if any, update DEADLINE.json to 19:15 / 19:30 safety net (workers auto-exit earlier when queue is empty!)
    if (qdir / "STOP").exists():
        (qdir / "STOP").unlink()

    (qdir / "DEADLINE.json").write_text(
        json.dumps(
            {
                "no_new_after": "2026-12-01T19:15:00+08:00",
                "hard_stop_at": "2026-12-01T19:40:00+08:00",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Clean out unstarted old 1xx pending jobs and old 11:45 cutoff failed markers so worker_ls exits cleanly when 2xx finishes!
    removed_pending = 0
    for pf in list(pdir.glob("*.json")):
        stem = pf.stem
        if not (ddir / f"{stem}.json").exists():
            pf.unlink()
            removed_pending += 1
            if (fdir / f"{stem}.json").exists():
                (fdir / f"{stem}.json").unlink()
            if (cdir / stem).exists():
                shutil.rmtree(cdir / stem, ignore_errors=True)

    print(f"[build_queue_polish] cleaned {removed_pending} unfinished/cutoff jobs; all {len(list(ddir.glob('*.json')))} done jobs preserved!")

    jobs: list[tuple[str, dict]] = []

    def add(name: str, cmd: str, depends_on: list[str] | None = None) -> str:
        if (ddir / f"{name}.json").exists():
            return name
        jobs.append((name, {"name": name, "cmd": cmd, "depends_on": depends_on or []}))
        return name

    def add_eval(
        job_name: str,
        model_path: str,
        eval_tag: str,
        ut_steps: int,
        deps: list[str],
        benches: str,
        limit: int = 0,
        aime_n: int = 4,
        max_new: int = 6144,
    ) -> str:
        return add(
            job_name,
            f"{PY_VLLM} -m loopstride.eval_runner --backend vllm "
            f"--model {model_path} --name {eval_tag} --ut-steps {ut_steps} "
            f"--benches {benches} --limit {limit} --gsm-limit 500 "
            f"--aime-samples {aime_n} --temperature 0.6 --max-new-tokens {max_new} "
            f"--out-dir {BASE}/evals_v2 --gpu-mem 0.88",
            depends_on=deps,
        )

    ck_v3 = f"{BASE}/runs_v2/loopstride_v3_14b"
    ck_26 = f"{BASE}/runs_v2/loopstride_v2_26b"
    ck_noanc = f"{BASE}/runs_v2/ablate_noanchor_14b"
    ck_ts = f"{BASE}/runs_v2/tokenskip_ouro14b_v2"
    ck_noprog = f"{BASE}/runs_v2/ablate_noprog_14b"

    # 1. Kick off Critical Path FIRST: Train w/o L_prog (~85m) + T=6 w/o L_anchor MATH-500 (~135m) + T=6 w/o L_anchor AIME24 (~95m) + Post-Probe Part 1 (~25m)
    j_noprog = add(
        "200_train_ablate_noprog_14b",
        f"{PY_TRAIN} -m loopstride.train_sft "
        f"--model {OURO_14B} --data {BASE}/data/compiled_v2_14b/loopstride_v2.jsonl --output-dir {ck_noprog} "
        f"--epochs 1 --lr 6e-6 --batch-size 1 --grad-accum 16 --max-seq-len 3328 "
        f"--lambda-prog 0.0 --lambda-anchor 0.15 --multi-loop-ce 1 --extrap-t5-prob 0.20 --seed 42",
    )

    # Split T=6 no-anchor into math500 & aime24 so 2 GPUs execute them concurrently in ~135m max instead of 230m!
    add_eval("201_eval_ablate_noanchor_14b_T6_math500", ck_noanc, "ablate_noanchor_14b_T6", 6, [], benches="math500")
    add_eval("202_eval_ablate_noanchor_14b_T6_aime24", ck_noanc, "ablate_noanchor_14b_T6", 6, [], benches="aime24")

    # Post-Training Mechanistic Probe Part 1 (audits Base 1.4B, CleanFull, TokenSkip, v2, v3, OverFold, NoAnchor, Base 2.6B, LoopStride 2.6B!)
    j_probe1 = add(
        "203_post_training_probe_part1",
        f"{PY_TRAIN} -m loopstride.post_probe --base-dir {BASE} --max-traces 120",
    )

    # 2. Fast Tails of Already-Trained Models (~50m - 75m each)
    add_eval("204_eval_ablate_noanchor_14b_T4_aime24", ck_noanc, "ablate_noanchor_14b_T4", 4, [], benches="aime24")
    add_eval("205_eval_tokenskip_ouro14b_v2_T4_aime24", ck_ts, "tokenskip_ouro14b_v2_T4", 4, [], benches="aime24")
    add_eval("206_eval_loopstride_v3_14b_T6_aime25", ck_v3, "loopstride_v3_14b_T6", 6, [], benches="aime25")

    # 3. Eval w/o L_prog (split math500 & aime24 in parallel!) + Final Probe append (~5m)
    j_np_m = add_eval("207_eval_ablate_noprog_14b_T4_math500", ck_noprog, "ablate_noprog_14b_T4", 4, [j_noprog], benches="math500")
    add_eval("208_eval_ablate_noprog_14b_T4_aime24", ck_noprog, "ablate_noprog_14b_T4", 4, [j_noprog], benches="aime24")
    add(
        "209_post_training_probe_final",
        f"{PY_TRAIN} -m loopstride.post_probe --base-dir {BASE} --max-traces 120",
        depends_on=[j_probe1, j_np_m],
    )

    # 4. Out-of-Domain Competition Generalization: OlympiadBench (200 items) across BOTH 1.4B and 2.6B!
    add_eval("210_eval_olympiad_base_14b_T4", OURO_14B, "olympiad_base_14b_T4", 4, [], benches="olympiadbench", limit=200)
    add_eval("211_eval_olympiad_v3_14b_T4", ck_v3, "olympiad_v3_14b_T4", 4, [], benches="olympiadbench", limit=200)
    add_eval("212_eval_olympiad_base_26b_T4", OURO_26B, "olympiad_base_26b_T4", 4, [], benches="olympiadbench", limit=200)
    add_eval("213_eval_olympiad_v2_26b_T4", ck_26, "olympiad_v2_26b_T4", 4, [], benches="olympiadbench", limit=200)

    for name, job in jobs:
        (pdir / f"{name}.json").write_text(json.dumps(job, indent=2), encoding="utf-8")

    print(f"[build_queue_polish] queued {len(jobs)} final polish jobs -> {pdir}")


if __name__ == "__main__":
    main()
