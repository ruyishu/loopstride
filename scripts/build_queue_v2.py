#!/usr/bin/env python3
"""Build LoopStride-v2 4-GPU Action Plan Queue (11:00 -> 21:55 CST, hard stop before 22:00 CST)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

BASE = "/data/ibu-bi-ai-share-disk/zk/project/loopstride"
PY_TRAIN = "/data/ibu-bi-ai-share-disk/zk/envs/nanoopd/bin/python"
PY_VLLM = "/data/ibu-bi-ai-share-disk/zk/envs/ouro_vllm/bin/python"

OURO_14B = "/data/ibu-bi-ai-share-disk/zk/project/ourloop/models/hf/Ouro-1.4B-Thinking"
OURO_26B = "/data/ibu-bi-ai-share-disk/zk/project/ourloop/models/hf/Ouro-2.6B-Thinking"
QWEN_17B = "/data/ibu-bi-ai-share-disk/zk/model/Qwen3-1.7B"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue-dir", default=f"{BASE}/queue_v2")
    args = ap.parse_args()

    pdir = Path(args.queue_dir) / "pending"
    pdir.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[str, dict]] = []

    def add(name: str, cmd: str, depends_on: list[str] | None = None) -> str:
        job = {"name": name, "cmd": cmd, "depends_on": depends_on or []}
        jobs.append((name, job))
        return name

    # =========================================================================
    # WAVE 2A (11:05 - 11:50 CST): Native <think> Pool + On-Policy Ouro Traces + 4-Shard StrideCompiler-v2
    # =========================================================================
    j_pool = add(
        "000_v2_offpolicy_pool",
        f"{PY_TRAIN} -m loopstride.native_data_v2 --mode pool --project-dir {BASE} --target-count 4600",
    )

    onpol_shards = []
    for s in range(4):
        jo = add(
            f"002_onpolicy_ouro14b_s{s}",
            f"{PY_VLLM} -m loopstride.native_data_v2 --mode onpolicy_shard "
            f"--prompts-file {BASE}/data/raw_train_pool.jsonl --model {OURO_14B} "
            f"--output {BASE}/data/v2_onpol.shard{s}.jsonl --num-shards 4 --shard-id {s} --per-shard 140",
            depends_on=[j_pool],
        )
        onpol_shards.append(jo)

    j_merge_raw_v2 = add(
        "004_merge_v2_pool",
        f"cat {BASE}/data/v2_onpol.shard*.jsonl {BASE}/data/v2_offpolicy_pool.jsonl > {BASE}/data/v2_merged_pool.jsonl && "
        f"wc -l {BASE}/data/v2_merged_pool.jsonl",
        depends_on=onpol_shards,
    )

    comp14_shards = []
    for s in range(4):
        jc = add(
            f"005_compile_v2_14b_s{s}",
            f"{PY_TRAIN} -m loopstride.stride_compiler_v2 "
            f"--inputs {BASE}/data/v2_merged_pool.jsonl --out-dir {BASE}/data/compiled_v2_14b "
            f"--model {OURO_14B} --keep-ratio 0.46 --tau 0.32 --num-shards 4 --shard-id {s}",
            depends_on=[j_merge_raw_v2],
        )
        comp14_shards.append(jc)

    j_merge_c14 = add(
        "008_merge_compiled_v2_14b",
        f"for k in loopstride_v2 clean_full_v2 overfold_v2 tokenskip_v2; do "
        f"cat {BASE}/data/compiled_v2_14b/${{k}}.shard*.jsonl > {BASE}/data/compiled_v2_14b/${{k}}.jsonl; "
        f"done && wc -l {BASE}/data/compiled_v2_14b/*.jsonl",
        depends_on=comp14_shards,
    )

    # =========================================================================
    # WAVE 2B & WAVE 3 (11:50 - 17:20 CST): Clean Sampling Baselines + Flagship LoopStride-v2-1.4B + 2x2 DD + Ablations
    # =========================================================================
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

    # M1 Flagship: LoopStride-v2-1.4B (Multi-loop CE + L_prog + L_anchor + 20% T=5 contraction unroll!)
    ckpt_m1 = f"{BASE}/runs_v2/loopstride_v2_14b"
    j_m1 = add(
        "010_train_loopstride_v2_14b",
        f"{PY_TRAIN} -m loopstride.train_sft "
        f"--model {OURO_14B} --data {BASE}/data/compiled_v2_14b/loopstride_v2.jsonl --output-dir {ckpt_m1} "
        f"--epochs 1 --lr 6e-6 --batch-size 1 --grad-accum 16 --max-seq-len 3328 "
        f"--lambda-prog 0.25 --prog-margin 0.08 --lambda-anchor 0.15 --multi-loop-ce 1 --extrap-t5-prob 0.20 --seed 42",
        depends_on=[j_merge_c14],
    )
    for d in (4, 3, 2, 6, 1):
        add_eval(f"011_eval_loopstride_v2_14b_T{d}", ckpt_m1, f"loopstride_v2_14b_T{d}", d, [j_m1])

    # Clean Sampling Official Baselines (T=4, 3, 2, 6 + Dense Qwen3-1.7B) under exact matched temp=0.6 & AIME Avg@4/Maj@4!
    for d in (4, 3, 2, 6):
        add_eval(f"012_base_ouro14b_v2_T{d}", OURO_14B, f"base_ouro14b_v2_T{d}", d, [j_pool])
    add_eval("014_base_qwen17b_v2", QWEN_17B, "base_qwen17b_v2", 1, [j_pool])

    # 2x2 Double Dissociation: Dense Qwen3-1.7B on exact same loopstride_v2 vs clean_full_v2!
    for variant_tag, dfile in [("stride", "loopstride_v2.jsonl"), ("cleanfull", "clean_full_v2.jsonl")]:
        ck_d = f"{BASE}/runs_v2/dense_qwen17b_{variant_tag}"
        jt_d = add(
            f"020_train_dense_qwen17b_{variant_tag}",
            f"{PY_TRAIN} -m loopstride.train_sft "
            f"--model {QWEN_17B} --data {BASE}/data/compiled_v2_14b/{dfile} --output-dir {ck_d} "
            f"--epochs 1 --lr 6e-6 --batch-size 1 --grad-accum 16 --max-seq-len 3328 "
            f"--lambda-prog 0.0 --lambda-anchor 0.0 --multi-loop-ce 0 --extrap-t5-prob 0.0",
            depends_on=[j_merge_c14],
        )
        add_eval(f"021_eval_dense_qwen17b_{variant_tag}", ck_d, f"dense_qwen17b_{variant_tag}_T1", 1, [jt_d])

    # CleanFull-Ouro-1.4B (Unfolded 100% steps control on LoopLM — completes the 2x2 Factorial Matrix!)
    ck_cf = f"{BASE}/runs_v2/cleanfull_ouro14b_v2"
    jt_cf = add(
        "022_train_cleanfull_ouro14b_v2",
        f"{PY_TRAIN} -m loopstride.train_sft "
        f"--model {OURO_14B} --data {BASE}/data/compiled_v2_14b/clean_full_v2.jsonl --output-dir {ck_cf} "
        f"--epochs 1 --lr 6e-6 --batch-size 1 --grad-accum 16 --max-seq-len 3328 "
        f"--lambda-prog 0.0 --lambda-anchor 0.15 --multi-loop-ce 1 --extrap-t5-prob 0.20",
        depends_on=[j_merge_c14],
    )
    for d in (4, 6):
        add_eval(f"023_eval_cleanfull_ouro14b_v2_T{d}", ck_cf, f"cleanfull_ouro14b_v2_T{d}", d, [jt_cf])

    # Orthogonal Ablation Ladder (stratified MATH-250 + full AIME24/25 Avg@4 for fast 30-min turnaround!)
    ablations = [
        ("024", "ablate_vanillace_14b", "loopstride_v2.jsonl", 0.0, 0.0, 0, 0.0, (4, 3, 6)),
        ("025", "ablate_noanchor_14b", "loopstride_v2.jsonl", 0.25, 0.0, 1, 0.0, (4, 6)),
        ("026", "ablate_noprog_14b", "loopstride_v2.jsonl", 0.0, 0.15, 1, 0.20, (4, 2)),
        ("027", "overfold_ouro14b_v2", "overfold_v2.jsonl", 0.25, 0.15, 1, 0.20, (4,)),
        ("028", "tokenskip_ouro14b_v2", "tokenskip_v2.jsonl", 0.0, 0.0, 1, 0.0, (4,)),
    ]
    for pref, atag, dfile, lp, la, mlc, et5, depths in ablations:
        ck_a = f"{BASE}/runs_v2/{atag}"
        jt_a = add(
            f"{pref}_train_{atag}",
            f"{PY_TRAIN} -m loopstride.train_sft "
            f"--model {OURO_14B} --data {BASE}/data/compiled_v2_14b/{dfile} --output-dir {ck_a} "
            f"--epochs 1 --lr 6e-6 --batch-size 1 --grad-accum 16 --max-seq-len 3328 "
            f"--lambda-prog {lp} --lambda-anchor {la} --multi-loop-ce {mlc} --extrap-t5-prob {et5}",
            depends_on=[j_merge_c14],
        )
        for d in depths:
            add_eval(
                f"{pref}_eval_{atag}_T{d}", ck_a, f"{atag}_T{d}", d, [jt_a],
                benches="math500,aime24,aime25", limit=250, max_new=5120,
            )

    # =========================================================================
    # WAVE 4 (17:20 - 21:45 CST): Scale Up to Ouro-2.6B + Online Stride-GRPO RL + OlympiadBench + Multi-Seed
    # =========================================================================
    comp26_shards = []
    for s in range(4):
        jc26 = add(
            f"030_compile_v2_26b_s{s}",
            f"{PY_TRAIN} -m loopstride.stride_compiler_v2 "
            f"--inputs {BASE}/data/v2_merged_pool.jsonl --out-dir {BASE}/data/compiled_v2_26b "
            f"--model {OURO_26B} --keep-ratio 0.44 --tau 0.34 --num-shards 4 --shard-id {s}",
            depends_on=[j_merge_raw_v2],
        )
        comp26_shards.append(jc26)

    j_merge_c26 = add(
        "031_merge_compiled_v2_26b",
        f"cat {BASE}/data/compiled_v2_26b/loopstride_v2.shard*.jsonl > {BASE}/data/compiled_v2_26b/loopstride_v2.jsonl && "
        f"wc -l {BASE}/data/compiled_v2_26b/loopstride_v2.jsonl",
        depends_on=comp26_shards,
    )

    for d in (4, 3, 6):
        add_eval(
            f"032_base_ouro26b_v2_T{d}", OURO_26B, f"base_ouro26b_v2_T{d}", d, [j_pool],
            benches="math500,aime24,aime25", limit=250, max_new=5120,
        )

    ck_26 = f"{BASE}/runs_v2/loopstride_v2_26b"
    jt_26 = add(
        "034_train_loopstride_v2_26b",
        f"{PY_TRAIN} -m loopstride.train_sft "
        f"--model {OURO_26B} --data {BASE}/data/compiled_v2_26b/loopstride_v2.jsonl --output-dir {ck_26} "
        f"--epochs 1 --lr 5e-6 --batch-size 1 --grad-accum 16 --max-seq-len 3072 --max-train-samples 3200 "
        f"--lambda-prog 0.25 --prog-margin 0.08 --lambda-anchor 0.15 --multi-loop-ce 1 --extrap-t5-prob 0.15",
        depends_on=[j_merge_c26],
    )
    for d in (4, 3, 6):
        add_eval(
            f"035_eval_loopstride_v2_26b_T{d}", ck_26, f"loopstride_v2_26b_T{d}", d, [jt_26],
            benches="math500,aime24,aime25", limit=250, max_new=5120,
        )

    # Online Clipped Stride-GRPO RL on LoopStride-v2-1.4B
    ck_rl = f"{BASE}/runs_v2/loopstride_v2_14b_grpo"
    jt_rl = add(
        "040_grpo_loopstride_v2_14b",
        f"{PY_TRAIN} -m loopstride.train_grpo "
        f"--model {ckpt_m1} --prompts {BASE}/data/raw_train_pool.jsonl --output-dir {ck_rl} "
        f"--steps 100 --group-size 6 --max-new-tokens 1600 --ref-len 1400 --brevity-coef 0.20 --lr 2e-6",
        depends_on=[j_m1],
    )
    for d in (4, 6):
        add_eval(f"041_eval_loopstride_v2_14b_grpo_T{d}", ck_rl, f"loopstride_v2_14b_grpo_T{d}", d, [jt_rl])

    # Extended OlympiadBench & BeyondAIME Benchmarks
    for etag, mpath, dep_l in [
        ("ext_base_ouro14b", OURO_14B, [j_pool]),
        ("ext_loopstride_v2_14b", ckpt_m1, [j_m1]),
        ("ext_loopstride_v2_14b_grpo", ck_rl, [jt_rl]),
    ]:
        add_eval(
            f"045_{etag}", mpath, f"{etag}_T4", 4, dep_l,
            benches="olympiadbench,beyondaime", limit=200, max_new=6144,
        )

    # Multi-Seed Replicate (Seed 101)
    ck_s101 = f"{BASE}/runs_v2/loopstride_v2_14b_seed101"
    jt_s101 = add(
        "050_train_loopstride_v2_14b_seed101",
        f"{PY_TRAIN} -m loopstride.train_sft "
        f"--model {OURO_14B} --data {BASE}/data/compiled_v2_14b/loopstride_v2.jsonl --output-dir {ck_s101} "
        f"--epochs 1 --lr 6e-6 --batch-size 1 --grad-accum 16 --max-seq-len 3328 "
        f"--lambda-prog 0.25 --prog-margin 0.08 --lambda-anchor 0.15 --multi-loop-ce 1 --extrap-t5-prob 0.20 --seed 101",
        depends_on=[j_merge_c14],
    )
    add_eval("051_eval_loopstride_v2_14b_seed101_T4", ck_s101, "loopstride_v2_14b_seed101_T4", 4, [jt_s101])

    for name, job in jobs:
        (pdir / f"{name}.json").write_text(json.dumps(job, indent=2), encoding="utf-8")

    print(f"[build_queue_v2] generated {len(jobs)} jobs -> {pdir}")


if __name__ == "__main__":
    main()
