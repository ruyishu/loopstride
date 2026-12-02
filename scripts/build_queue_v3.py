#!/usr/bin/env python3
"""Update queue_v2 with the approved Overnight LoopStride-v3 Final Push Plan (21:35 -> 11:45 CST, release before 12:00).

Preserves ALL completed done/ receipts and ALL currently active claims/, removes obsolete unstarted pending jobs,
and inserts the exact prioritized DAG for:
- Wave A (Seamless Phase 0): CleanFull-1.4B SFT, OverFold-v2-1.4B SFT (already running!), Ouro-2.6B SFT (using s0+s1 on disk!)
- Wave B (Flagship v3): 2-GPU vLLM On-Policy G=4 Rollout -> Merge Hybrid Stride-DPO -> Train LoopStride-v3-1.4B -> Eval T=4/3/6
- Wave C (GRPO + 2x2 + Pareto): Fixed Stride-GRPO on v3 -> Eval T=4; Eval OverFold-v2, CleanFull-1.4B, TokenSkip-v2
- Wave D (Cross-Scale 2.6B): Base 2.6B vs LoopStride-2.6B at T=4 (full) & T=6 (MATH-250 + AIME24)
- Wave E (Ablations + Mechanistic Probe + OOD): w/o L_anchor+T5 (T=4,6), w/o L_prog (T=4,3), Post-Probe, OlympiadBench
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

BASE = "/data/ibu-bi-ai-share-disk/zk/project/loopstride"
PY_TRAIN = "/data/ibu-bi-ai-share-disk/zk/envs/nanoopd/bin/python"
PY_VLLM = "/data/ibu-bi-ai-share-disk/zk/envs/ouro_vllm/bin/python"

OURO_14B = "/data/ibu-bi-ai-share-disk/zk/project/ourloop/models/hf/Ouro-1.4B-Thinking"
OURO_26B = "/data/ibu-bi-ai-share-disk/zk/project/ourloop/models/hf/Ouro-2.6B-Thinking"
CKPT_V2 = f"{BASE}/runs_v2/loopstride_v2_14b"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue-dir", default=f"{BASE}/queue_v2")
    args = ap.parse_args()

    qdir = Path(args.queue_dir)
    pdir = qdir / "pending"
    ddir = qdir / "done"
    cdir = qdir / "claims"
    pdir.mkdir(parents=True, exist_ok=True)

    # 1. Remove ONLY unstarted, unclaimed pending JSONs so active claims & done receipts are 100% preserved
    removed = 0
    for pf in list(pdir.glob("*.json")):
        stem = pf.stem
        if (ddir / f"{stem}.json").exists() or (cdir / stem).exists():
            continue
        pf.unlink()
        removed += 1
    print(f"[build_queue_v3] pruned {removed} unstarted old pending jobs (all done/ & active claims/ preserved)")

    # 2. Write live DEADLINE.json for tomorrow 12:00 CST release (11:10 no-new, 11:45 hard-stop)
    (qdir / "DEADLINE.json").write_text(
        json.dumps(
            {
                "no_new_after": "2026-12-01T11:10:00+08:00",
                "hard_stop_at": "2026-12-01T11:45:00+08:00",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    jobs: list[tuple[str, dict]] = []

    def add(name: str, cmd: str, depends_on: list[str] | None = None) -> str:
        # Never overwrite an already-done or actively-claimed job!
        if (ddir / f"{name}.json").exists() or (cdir / name).exists():
            return name
        jobs.append((name, {"name": name, "cmd": cmd, "depends_on": depends_on or []}))
        return name

    def add_eval(
        job_name: str,
        model_path: str,
        eval_tag: str,
        ut_steps: int,
        deps: list[str],
        benches: str = "math500,gsm8k,aime24,aime25",
        limit: int = 0,
        gsm_limit: int = 500,
        aime_n: int = 4,
        max_new: int = 6144,
    ) -> str:
        return add(
            job_name,
            f"{PY_VLLM} -m loopstride.eval_runner --backend vllm "
            f"--model {model_path} --name {eval_tag} --ut-steps {ut_steps} "
            f"--benches {benches} --limit {limit} --gsm-limit {gsm_limit} "
            f"--aime-samples {aime_n} --temperature 0.6 --max-new-tokens {max_new} "
            f"--out-dir {BASE}/evals_v2 --gpu-mem 0.88",
            depends_on=deps,
        )

    # Known already-done dependencies from today
    DEP_C14 = "008_merge_compiled_v2_14b"
    DEP_V2 = "010_train_loopstride_v2_14b"
    DEP_26_S0 = "030_compile_v2_26b_s0"
    DEP_26_S1 = "030_compile_v2_26b_s1"

    # =========================================================================
    # PRIORITY 1 (21:35 - 23:10): On-Policy v3 Rollout (2 shards) + 2.6B SFT (using s0+s1 on disk!) + CleanFull-1.4B SFT
    # Note: 021a_train_overfold_ouro14b_v2 is ALREADY running on LC1!
    # =========================================================================
    # Merge existing 2.6B s0+s1 (2,430 native Ouro-2.6B compiled traces, 0s compile time!)
    j_m26 = add(
        "100_merge_compiled_v2_26b_s01",
        f"cat {BASE}/data/compiled_v2_26b/loopstride_v2.shard0.jsonl "
        f"{BASE}/data/compiled_v2_26b/loopstride_v2.shard1.jsonl "
        f"> {BASE}/data/compiled_v2_26b/loopstride_v2_s01.jsonl && "
        f"wc -l {BASE}/data/compiled_v2_26b/loopstride_v2_s01.jsonl",
        depends_on=[DEP_26_S0, DEP_26_S1],
    )

    # 2-GPU vLLM On-Policy G=4 Rollout from LoopStride-v2-1.4B (~42m per GPU -> 3,040 trajectories!)
    r_shards = []
    for s in (0, 1):
        jr = add(
            f"101_onpolicy_v3_rollout_s{s}",
            f"{PY_VLLM} -m loopstride.onpolicy_v3 --mode rollout --base-dir {BASE} "
            f"--model {CKPT_V2} --output {BASE}/data/v3_onpol.shard{s}.jsonl "
            f"--num-shards 2 --shard-id {s} --total-prompts 760 --group-size 4 --max-tokens 2560 --temperature 0.75",
            depends_on=[DEP_V2],
        )
        r_shards.append(jr)

    j_merge_v3 = add(
        "102_merge_v3_dpo_dataset",
        f"{PY_TRAIN} -m loopstride.onpolicy_v3 --mode merge --base-dir {BASE} "
        f"--output {BASE}/data/v3_onpolicy_dpo.jsonl --max-offpolicy-pairs 1300",
        depends_on=r_shards + [DEP_C14],
    )

    # Flagship LoopStride-v3-1.4B Training (On-Policy Shortest-Verified + Length-Normalized Loop-DPO + L_prog + L_anchor + T=5!)
    ck_v3 = f"{BASE}/runs_v2/loopstride_v3_14b"
    j_v3 = add(
        "103_train_loopstride_v3_14b",
        f"{PY_TRAIN} -m loopstride.train_v3_dpo "
        f"--model {CKPT_V2} --data {BASE}/data/v3_onpolicy_dpo.jsonl --output-dir {ck_v3} "
        f"--epochs 1 --lr 4e-6 --grad-accum 16 --max-seq-len 2688 "
        f"--beta 2.0 --alpha-sft 1.0 --alpha-dpo 0.45 --lambda-prog 0.25 --lambda-anchor 0.15 --extrap-t5-prob 0.20 --seed 42",
        depends_on=[j_merge_v3],
    )

    # Train Ouro-2.6B LoopStride (~85m on 1 L20 using 2,430 native compiled traces)
    ck_26 = f"{BASE}/runs_v2/loopstride_v2_26b"
    j_t26 = add(
        "104_train_loopstride_v2_26b",
        f"{PY_TRAIN} -m loopstride.train_sft "
        f"--model {OURO_26B} --data {BASE}/data/compiled_v2_26b/loopstride_v2_s01.jsonl --output-dir {ck_26} "
        f"--epochs 1 --lr 5e-6 --batch-size 1 --grad-accum 16 --max-seq-len 3072 "
        f"--lambda-prog 0.25 --prog-margin 0.08 --lambda-anchor 0.15 --multi-loop-ce 1 --extrap-t5-prob 0.15 --seed 42",
        depends_on=[j_m26],
    )

    # Train CleanFull-Ouro-1.4B (Completes 2x2 Architecture x Data Causal Double Dissociation Matrix!)
    ck_cf = f"{BASE}/runs_v2/cleanfull_ouro14b_v2"
    if (ddir / "022_train_cleanfull_ouro14b_v2.json").exists() or (cdir / "022_train_cleanfull_ouro14b_v2").exists():
        j_cf = "022_train_cleanfull_ouro14b_v2"
    else:
        j_cf = add(
            "105_train_cleanfull_ouro14b_v2",
            f"{PY_TRAIN} -m loopstride.train_sft "
            f"--model {OURO_14B} --data {BASE}/data/compiled_v2_14b/clean_full_v2.jsonl --output-dir {ck_cf} "
            f"--epochs 1 --lr 6e-6 --batch-size 1 --grad-accum 16 --max-seq-len 3328 "
            f"--lambda-prog 0.0 --lambda-anchor 0.15 --multi-loop-ce 1 --extrap-t5-prob 0.20 --seed 42",
            depends_on=[DEP_C14],
        )

    # =========================================================================
    # PRIORITY 2 (00:30 - 06:00): Flagship v3 Full Evals (T=4, T=3, T=6) + GRPO + 2.6B T=4 + Pareto Controls
    # =========================================================================
    j_ev_v3_t4 = add_eval("110_eval_loopstride_v3_14b_T4", ck_v3, "loopstride_v3_14b_T4", 4, [j_v3])

    # Eval OverFold-v2 (already training on LC1 as 021a_train_overfold_ouro14b_v2!) -> Pareto extreme compression endpoint
    ck_over = f"{BASE}/runs_v2/overfold_ouro14b_v2"
    add_eval("111_eval_overfold_ouro14b_v2_T4", ck_over, "overfold_ouro14b_v2_T4", 4, ["021a_train_overfold_ouro14b_v2"])

    # Full Evals for Ouro-2.6B (Base vs LoopStride at T=4, exact matched 6144 protocol!)
    add_eval("112_eval_base_ouro26b_v2_T4", OURO_26B, "base_ouro26b_v2_T4", 4, [])
    add_eval("113_eval_loopstride_v2_26b_T4", ck_26, "loopstride_v2_26b_T4", 4, [j_t26])

    # Fixed Online Stride-GRPO on top of LoopStride-v3-1.4B (~65m) + Full Eval T=4
    ck_grpo = f"{BASE}/runs_v2/loopstride_v3_grpo_14b"
    j_grpo = add(
        "114_grpo_loopstride_v3_14b",
        f"{PY_TRAIN} -m loopstride.train_grpo "
        f"--model {ck_v3} --prompts {BASE}/data/raw_train_pool.jsonl --output-dir {ck_grpo} "
        f"--steps 70 --group-size 4 --max-new-tokens 2048 --ref-len 1500 --brevity-coef 0.25 --lr 2e-6 --seed 42",
        depends_on=[j_v3],
    )
    j_ev_grpo_t4 = add_eval("115_eval_loopstride_v3_grpo_14b_T4", ck_grpo, "loopstride_v3_grpo_14b_T4", 4, [j_grpo])

    # CleanFull-Ouro-1.4B Full Eval T=4 (Completes 2x2 Matrix!)
    add_eval("116_eval_cleanfull_ouro14b_v2_T4", ck_cf, "cleanfull_ouro14b_v2_T4", 4, [j_cf])

    # LoopStride-v3-1.4B Depth Sweep: T=3 and T=6 (Extrapolation Anti-Collapse Proof!)
    add_eval("117_eval_loopstride_v3_14b_T3", ck_v3, "loopstride_v3_14b_T3", 3, [j_v3])
    add_eval("118_eval_loopstride_v3_14b_T6", ck_v3, "loopstride_v3_14b_T6", 6, [j_v3], benches="math500,aime24,aime25")

    # =========================================================================
    # PRIORITY 3 (05:30 - 11:10): TokenSkip Baseline + Loss Ablations + 2.6B T=6 + Post-Probe + OlympiadBench
    # =========================================================================
    # TokenSkip-v2 Baseline (Proves step/clause-level stride folding beats token-level pruning!)
    ck_ts = f"{BASE}/runs_v2/tokenskip_ouro14b_v2"
    j_ts = add(
        "120_train_tokenskip_ouro14b_v2",
        f"{PY_TRAIN} -m loopstride.train_sft "
        f"--model {OURO_14B} --data {BASE}/data/compiled_v2_14b/tokenskip_v2.jsonl --output-dir {ck_ts} "
        f"--epochs 1 --lr 6e-6 --batch-size 1 --grad-accum 16 --max-seq-len 3328 "
        f"--lambda-prog 0.0 --lambda-anchor 0.0 --multi-loop-ce 1 --extrap-t5-prob 0.0 --seed 42",
        depends_on=[DEP_C14],
    )
    add_eval("121_eval_tokenskip_ouro14b_v2_T4", ck_ts, "tokenskip_ouro14b_v2_T4", 4, [j_ts], benches="math500,aime24")

    # Loss Ablation 1: w/o L_anchor & w/o T=5 extrap (Proves L_anchor+T5 is what cures T=6 collapse!)
    ck_noanc = f"{BASE}/runs_v2/ablate_noanchor_14b"
    j_noanc = add(
        "122_train_ablate_noanchor_14b",
        f"{PY_TRAIN} -m loopstride.train_sft "
        f"--model {OURO_14B} --data {BASE}/data/compiled_v2_14b/loopstride_v2.jsonl --output-dir {ck_noanc} "
        f"--epochs 1 --lr 6e-6 --batch-size 1 --grad-accum 16 --max-seq-len 3328 "
        f"--lambda-prog 0.25 --prog-margin 0.08 --lambda-anchor 0.0 --multi-loop-ce 1 --extrap-t5-prob 0.0 --seed 42",
        depends_on=[DEP_C14],
    )
    j_ev_noanc_t4 = add_eval("123_eval_ablate_noanchor_14b_T4", ck_noanc, "ablate_noanchor_14b_T4", 4, [j_noanc], benches="math500,aime24")
    add_eval("124_eval_ablate_noanchor_14b_T6", ck_noanc, "ablate_noanchor_14b_T6", 6, [j_noanc], benches="math500,aime24")

    # Loss Ablation 2: w/o L_prog (Proves cross-loop monotonic progress loss drives latent stride accuracy!)
    ck_noprog = f"{BASE}/runs_v2/ablate_noprog_14b"
    j_noprog = add(
        "125_train_ablate_noprog_14b",
        f"{PY_TRAIN} -m loopstride.train_sft "
        f"--model {OURO_14B} --data {BASE}/data/compiled_v2_14b/loopstride_v2.jsonl --output-dir {ck_noprog} "
        f"--epochs 1 --lr 6e-6 --batch-size 1 --grad-accum 16 --max-seq-len 3328 "
        f"--lambda-prog 0.0 --lambda-anchor 0.15 --multi-loop-ce 1 --extrap-t5-prob 0.20 --seed 42",
        depends_on=[DEP_C14],
    )
    j_ev_noprog_t4 = add_eval("126_eval_ablate_noprog_14b_T4", ck_noprog, "ablate_noprog_14b_T4", 4, [j_noprog], benches="math500,aime24")
    add_eval("127_eval_ablate_noprog_14b_T3", ck_noprog, "ablate_noprog_14b_T3", 3, [j_noprog], benches="math500,aime24")

    # Cross-Scale T=6 Extrapolation on Ouro-2.6B (MATH-250 stratified + full AIME24 N=4)
    add_eval(
        "128_eval_base_ouro26b_v2_T6", OURO_26B, "base_ouro26b_v2_T6", 6, [],
        benches="math500,aime24", limit=250, max_new=6144,
    )
    add_eval(
        "129_eval_loopstride_v2_26b_T6", ck_26, "loopstride_v2_26b_T6", 6, [j_t26],
        benches="math500,aime24", limit=250, max_new=6144,
    )

    # Post-Training Mechanistic Probe (Figure 4: Loop Starvation & r4->r6 flip reduction)
    add(
        "130_post_training_probe",
        f"{PY_TRAIN} -m loopstride.post_probe --base-dir {BASE} --max-traces 120",
        depends_on=[j_ev_v3_t4, j_ev_grpo_t4, j_ev_noanc_t4, j_ev_noprog_t4],
    )

    # Out-of-Domain Competition Generalization: OlympiadBench (200 problems)
    add_eval("131_eval_olympiad_base_14b_T4", OURO_14B, "olympiad_base_14b_T4", 4, [], benches="olympiadbench", limit=200)
    add_eval("132_eval_olympiad_v3_14b_T4", ck_v3, "olympiad_v3_14b_T4", 4, [j_v3], benches="olympiadbench", limit=200)

    for name, job in jobs:
        (pdir / f"{name}.json").write_text(json.dumps(job, indent=2), encoding="utf-8")

    print(f"[build_queue_v3] wrote {len(jobs)} new prioritized v3 jobs -> {pdir}")


if __name__ == "__main__":
    main()
