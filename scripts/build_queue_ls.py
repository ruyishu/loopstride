#!/usr/bin/env python3
"""Build the complete 24-hour 4-GPU DAG Queue for LoopStride (Stage 0 -> Stage 1 -> Stage 2 -> Stage 3).

Designed around the user's 3 check-in milestones on 2026-11-30:
- Check-in 1 (12:00 CST): Stage 0 Phase Diagram + Step/Stride Compilation + Wave 1/2 1.4B Flagship, Baselines, & Dense/Loop Double Dissociation!
- Check-in 2 (18:00 CST): Full 1.4B Orthogonal Loss/Threshold Ablations + Early-Exit Gate Comparison + LoopStride-2.6B SFT & Depth Scaling!
- Check-in 3 (23:00 CST): Online Stride-GRPO RL (1.4B & 2.6B) + Multi-Sample (Avg@8/Maj@8) Competition Benchmarks + 3-Seed Significance!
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
QWEN_17B = "/data/ibu-bi-ai-share-disk/zk/model/Qwen3-1.7B"
QWEN_8B = "/data/ibu-bi-ai-share-disk/zk/model/Qwen3-8B"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue-dir", default=f"{BASE}/queue")
    args = ap.parse_args()

    pdir = Path(args.queue_dir) / "pending"
    pdir.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, dict]] = []

    def add(name: str, cmd: str, depends_on: list[str] | None = None, workers: list[str] | None = None) -> str:
        job = {"name": name, "cmd": cmd, "depends_on": depends_on or []}
        if workers:
            job["workers"] = workers
        jobs.append((name, job))
        return name

    # =========================================================================
    # WAVE 0: Data Prep + 4-Shard Step Normalization + Stage 0 Zero-Training Gate + Official Baselines
    # =========================================================================
    j_prep = add(
        "000_prep_data",
        f"{PY_TRAIN} -m loopstride.data_prep --project-dir {BASE} --max-train 8000",
    )

    norm_shards = []
    for s in range(4):
        jn = add(
            f"005_step_norm_s{s}",
            f"{PY_VLLM} -m loopstride.step_normalizer "
            f"--input {BASE}/data/raw_train_pool.jsonl "
            f"--output {BASE}/data/norm_steps.shard{s}.jsonl "
            f"--model {QWEN_8B} --num-shards 4 --shard-id {s} --gpu-mem 0.86",
            depends_on=[j_prep],
        )
        norm_shards.append(jn)

    j_merge_norm = add(
        "009_merge_norm_steps",
        f"cat {BASE}/data/norm_steps.shard*.jsonl > {BASE}/data/norm_steps.jsonl && wc -l {BASE}/data/norm_steps.jsonl",
        depends_on=norm_shards,
    )

    # Stage 0 Zero-Training Diagnostic (runs immediately once shard 0 of norm_steps is ready!)
    add(
        "010_stage0_diagnostic_phase_diagram",
        f"{PY_TRAIN} -m loopstride.pilot_stage0 "
        f"--steps-file {BASE}/data/norm_steps.shard0.jsonl "
        f"--ouro14b {OURO_14B} --ouro26b {OURO_26B} --dense17b {QWEN_17B} "
        f"--out-json {BASE}/reports/stage0_phase_diagram.json "
        f"--out-md {BASE}/reports/STAGE0_REPORT.md",
        depends_on=[norm_shards[0]],
    )

    # Official Untrained Baselines across T=1,2,3,4,6 (at 8192 tokens -> extracts acc@512,1K,2K,4K,8K simultaneously!)
    for t_val in (4, 2, 3, 6, 1):
        add(
            f"012_base_ouro14b_T{t_val}",
            f"{PY_VLLM} -m loopstride.eval_runner --backend vllm "
            f"--model {OURO_14B} --name base_ouro14b_T{t_val} --ut-steps {t_val} "
            f"--benches math500,gsm8k,aime24,aime25 --max-new-tokens 8192 --gpu-mem 0.88",
            depends_on=[j_prep],
        )

    add(
        "014_base_qwen17b_dense",
        f"{PY_VLLM} -m loopstride.eval_runner --backend vllm "
        f"--model {QWEN_17B} --name base_qwen17b_dense --ut-steps 1 "
        f"--benches math500,gsm8k,aime24,aime25 --max-new-tokens 8192 --gpu-mem 0.88",
        depends_on=[j_prep],
    )

    # =========================================================================
    # WAVE 1: 4-Shard Counterfactual 4-Loop Stride Compilation (Ouro-1.4B)
    # =========================================================================
    comp14_shards = []
    for s in range(4):
        jc = add(
            f"020_compile_14b_s{s}",
            f"{PY_TRAIN} -m loopstride.stride_compiler "
            f"--input {BASE}/data/norm_steps.jsonl "
            f"--out-dir {BASE}/data/compiled_14b "
            f"--model {OURO_14B} --taus 0.35,0.15,0.70 --max-stride 4 "
            f"--num-shards 4 --shard-id {s}",
            depends_on=[j_merge_norm],
        )
        comp14_shards.append(jc)

    j_merge_comp14 = add(
        "024_merge_compiled_14b",
        f"for k in tau035 tau015 tau070 clean_full overfold_d4 tokenskip_matched; do "
        f"cat {BASE}/data/compiled_14b/${{k}}.shard*.jsonl > {BASE}/data/compiled_14b/${{k}}.jsonl; "
        f"done && wc -l {BASE}/data/compiled_14b/*.jsonl",
        depends_on=comp14_shards,
    )

    # =========================================================================
    # WAVE 2 (Target before 12:00 Noon): Flagship LoopStride-1.4B + 2x2 Double Dissociation + Key Baselines
    # =========================================================================
    def add_sft_and_eval(
        prefix: str,
        tag: str,
        model_in: str,
        data_jsonl: str,
        deps: list[str],
        lam_prog: float = 0.30,
        lam_anc: float = 0.15,
        lr: float = 1.5e-5,
        batch_sz: int = 2,
        grad_acc: int = 8,
        epochs: int = 2,
        seed: int = 42,
        eval_depths: tuple[int, ...] = (4, 2, 3, 6),
        benches: str = "math500,gsm8k,aime24,aime25",
    ) -> str:
        ckpt = f"{BASE}/runs/{tag}"
        j_tr = add(
            f"{prefix}_train_{tag}",
            f"{PY_TRAIN} -m loopstride.train_sft "
            f"--model {model_in} --data {data_jsonl} --output-dir {ckpt} "
            f"--epochs {epochs} --lr {lr} --batch-size {batch_sz} --grad-accum {grad_acc} "
            f"--lambda-prog {lam_prog} --lambda-anchor {lam_anc} --seed {seed}",
            depends_on=deps,
        )
        for d in eval_depths:
            add(
                f"{prefix}_eval_{tag}_T{d}",
                f"{PY_VLLM} -m loopstride.eval_runner --backend vllm "
                f"--model {ckpt} --name {tag}_T{d} --ut-steps {d} "
                f"--benches {benches} --max-new-tokens 8192 --gpu-mem 0.88",
                depends_on=[j_tr],
            )
        return j_tr

    # M1: Flagship LoopStride-1.4B (tau=0.35 + L_prog + L_anchor)
    j_m1 = add_sft_and_eval(
        "030", "loopstride_14b", OURO_14B, f"{BASE}/data/compiled_14b/tau035.jsonl",
        deps=[j_merge_comp14], lam_prog=0.30, lam_anc=0.15, eval_depths=(4, 1, 2, 3, 6),
    )

    # Hard-truncated budget verification on MATH-500 (1024 & 2048 hard cap) for M1 vs Official Base
    for bcap in (1024, 2048):
        add(
            f"031_hardcap_loopstride14b_B{bcap}",
            f"{PY_VLLM} -m loopstride.eval_runner --backend vllm "
            f"--model {BASE}/runs/loopstride_14b --name loopstride_14b_hardB{bcap} --ut-steps 4 "
            f"--benches math500,aime24,aime25 --max-new-tokens {bcap} --gpu-mem 0.88",
            depends_on=[j_m1],
        )

    # DD1 & DD2: 2x2 Double Dissociation on Dense Qwen3-1.7B (Exact same folded data vs CleanFull data!)
    add_sft_and_eval(
        "032", "dense_qwen17b_stride", QWEN_17B, f"{BASE}/data/compiled_14b/tau035.jsonl",
        deps=[j_merge_comp14], lam_prog=0.0, lam_anc=0.0, eval_depths=(1,),
    )
    add_sft_and_eval(
        "033", "dense_qwen17b_cleanfull", QWEN_17B, f"{BASE}/data/compiled_14b/clean_full.jsonl",
        deps=[j_merge_comp14], lam_prog=0.0, lam_anc=0.0, eval_depths=(1,),
    )

    # B1: CleanFull-Ouro-1.4B (0 steps skipped — isolates step-striding from filler removal!)
    add_sft_and_eval(
        "034", "cleanfull_ouro14b", OURO_14B, f"{BASE}/data/compiled_14b/clean_full.jsonl",
        deps=[j_merge_comp14], lam_prog=0.0, lam_anc=0.15, eval_depths=(4, 2, 6),
    )

    # A1: VanillaCE-Stride-Ouro-1.4B (Folded data with vanilla CE only, w/o L_prog & w/o L_anchor)
    add_sft_and_eval(
        "035", "vanillace_stride_14b", OURO_14B, f"{BASE}/data/compiled_14b/tau035.jsonl",
        deps=[j_merge_comp14], lam_prog=0.0, lam_anc=0.0, eval_depths=(4, 2, 3, 6),
    )

    # B2: OverFold-Ouro-1.4B (Blind fixed stride=4 deleting milestones — proves Milestone Guard necessity!)
    add_sft_and_eval(
        "036", "overfold_ouro14b", OURO_14B, f"{BASE}/data/compiled_14b/overfold_d4.jsonl",
        deps=[j_merge_comp14], lam_prog=0.30, lam_anc=0.15, eval_depths=(4, 2),
    )

    # B3: TokenSkip-Ouro-1.4B (Matched-ratio perplexity token pruning baseline)
    add_sft_and_eval(
        "037", "tokenskip_ouro14b", OURO_14B, f"{BASE}/data/compiled_14b/tokenskip_matched.jsonl",
        deps=[j_merge_comp14], lam_prog=0.0, lam_anc=0.0, eval_depths=(4, 2),
    )

    # =========================================================================
    # WAVE 3 (Target before 18:00): Orthogonal Ablations + Dynamic Early-Exit Baseline + Scale-up to Ouro-2.6B
    # =========================================================================
    # A2: w/o L_prog (Anchor only)
    add_sft_and_eval(
        "040", "ablate_noprog_14b", OURO_14B, f"{BASE}/data/compiled_14b/tau035.jsonl",
        deps=[j_merge_comp14], lam_prog=0.0, lam_anc=0.15, eval_depths=(4, 2, 3, 6),
    )
    # A3: w/o L_anchor (Prog only — isolates cure of high-loop T=4/6 overthinking!)
    add_sft_and_eval(
        "041", "ablate_noanchor_14b", OURO_14B, f"{BASE}/data/compiled_14b/tau035.jsonl",
        deps=[j_merge_comp14], lam_prog=0.30, lam_anc=0.0, eval_depths=(4, 2, 3, 6),
    )
    # A4 & A5: Stride Threshold Pareto Sweep (tau=0.15 conservative vs tau=0.70 aggressive)
    add_sft_and_eval(
        "042", "loopstride_14b_tau015", OURO_14B, f"{BASE}/data/compiled_14b/tau015.jsonl",
        deps=[j_merge_comp14], lam_prog=0.30, lam_anc=0.15, eval_depths=(4, 2),
    )
    add_sft_and_eval(
        "043", "loopstride_14b_tau070", OURO_14B, f"{BASE}/data/compiled_14b/tau070.jsonl",
        deps=[j_merge_comp14], lam_prog=0.30, lam_anc=0.15, eval_depths=(4, 2),
    )

    # Dynamic Loop Early-Exit Gate Baseline (Ouro Native Gate at thresholds 0.60, 0.80) on MATH-500 (200 subset for HF speed) & AIME24
    for eth in (0.60, 0.80):
        etag = int(round(eth * 100))
        add(
            f"044_earlyexit_ouro14b_th{etag}",
            f"{PY_TRAIN} -m loopstride.eval_runner --backend hf_exit "
            f"--model {OURO_14B} --name earlyexit_ouro14b_th{etag} --ut-steps 4 "
            f"--exit-threshold {eth} --benches math500,aime24 --limit 200 --max-new-tokens 4096 --hf-batch-size 8",
            depends_on=[j_prep],
        )

    # Scale Up to Ouro-2.6B-Thinking: Baselines + Stride Compiler + LoopStride-2.6B SFT + VanillaCE-2.6B!
    for t_val in (4, 3, 2, 6):
        add(
            f"045_base_ouro26b_T{t_val}",
            f"{PY_VLLM} -m loopstride.eval_runner --backend vllm "
            f"--model {OURO_26B} --name base_ouro26b_T{t_val} --ut-steps {t_val} "
            f"--benches math500,gsm8k,aime24,aime25 --max-new-tokens 8192 --gpu-mem 0.88",
            depends_on=[j_prep],
        )

    comp26_shards = []
    for s in range(4):
        jc26 = add(
            f"046_compile_26b_s{s}",
            f"{PY_TRAIN} -m loopstride.stride_compiler "
            f"--input {BASE}/data/norm_steps.jsonl "
            f"--out-dir {BASE}/data/compiled_26b "
            f"--model {OURO_26B} --taus 0.35 --max-stride 4 "
            f"--num-shards 4 --shard-id {s}",
            depends_on=[j_merge_norm],
        )
        comp26_shards.append(jc26)

    j_merge_comp26 = add(
        "047_merge_compiled_26b",
        f"cat {BASE}/data/compiled_26b/tau035.shard*.jsonl > {BASE}/data/compiled_26b/tau035.jsonl && "
        f"wc -l {BASE}/data/compiled_26b/tau035.jsonl",
        depends_on=comp26_shards,
    )

    j_m26 = add_sft_and_eval(
        "048", "loopstride_26b", OURO_26B, f"{BASE}/data/compiled_26b/tau035.jsonl",
        deps=[j_merge_comp26], lam_prog=0.30, lam_anc=0.15, lr=1.0e-5, batch_sz=1, grad_acc=16,
        eval_depths=(4, 3, 2, 6),
    )

    add_sft_and_eval(
        "049", "vanillace_stride_26b", OURO_26B, f"{BASE}/data/compiled_26b/tau035.jsonl",
        deps=[j_merge_comp26], lam_prog=0.0, lam_anc=0.0, lr=1.0e-5, batch_sz=1, grad_acc=16,
        eval_depths=(4, 3, 6),
    )

    # =========================================================================
    # WAVE 4 (Target before 23:00): Online Stride-GRPO RL + Olympiad/BeyondAIME + Avg@8/Maj@8 + 3-Seed Stats
    # =========================================================================
    j_rl14 = add(
        "050_grpo_loopstride_14b",
        f"{PY_TRAIN} -m loopstride.train_grpo "
        f"--model {BASE}/runs/loopstride_14b --prompts {BASE}/data/raw_train_pool.jsonl "
        f"--output-dir {BASE}/runs/loopstride_14b_rl --steps 120 --group-size 6 "
        f"--max-new-tokens 1280 --ref-len 1024 --brevity-coef 0.25 --lr 3e-6",
        depends_on=[j_m1],
    )
    for d in (4, 2, 3, 6):
        add(
            f"051_eval_loopstride_14b_rl_T{d}",
            f"{PY_VLLM} -m loopstride.eval_runner --backend vllm "
            f"--model {BASE}/runs/loopstride_14b_rl --name loopstride_14b_rl_T{d} --ut-steps {d} "
            f"--benches math500,gsm8k,aime24,aime25,olympiadbench,beyondaime --max-new-tokens 8192 --gpu-mem 0.88",
            depends_on=[j_rl14],
        )

    # Extended Competition Benchmarks (OlympiadBench-300 & BeyondAIME-100) for Base vs LoopStride SFT (1.4B & 2.6B)
    for m_tag, m_path, dep_list in [
        ("base_ouro14b_ext", OURO_14B, [j_prep]),
        ("loopstride_14b_ext", f"{BASE}/runs/loopstride_14b", [j_m1]),
        ("base_ouro26b_ext", OURO_26B, [j_prep]),
        ("loopstride_26b_ext", f"{BASE}/runs/loopstride_26b", [j_m26]),
    ]:
        add(
            f"053_ext_{m_tag}",
            f"{PY_VLLM} -m loopstride.eval_runner --backend vllm "
            f"--model {m_path} --name {m_tag}_T4 --ut-steps 4 "
            f"--benches olympiadbench,beyondaime,gpqa_diamond --max-new-tokens 8192 --gpu-mem 0.88",
            depends_on=dep_list,
        )

    # High-Precision Multi-Sample (Avg@8 / Maj@8 / Pass@8) on AIME24, AIME25, & MATH-500
    for m_tag, m_path, dep_list in [
        ("base_ouro14b_N8", OURO_14B, [j_prep]),
        ("loopstride_14b_N8", f"{BASE}/runs/loopstride_14b", [j_m1]),
        ("loopstride_14b_rl_N8", f"{BASE}/runs/loopstride_14b_rl", [j_rl14]),
        ("base_ouro26b_N8", OURO_26B, [j_prep]),
        ("loopstride_26b_N8", f"{BASE}/runs/loopstride_26b", [j_m26]),
    ]:
        add(
            f"055_maj8_{m_tag}",
            f"{PY_VLLM} -m loopstride.eval_runner --backend vllm "
            f"--model {m_path} --name {m_tag}_T4 --ut-steps 4 "
            f"--benches aime24,aime25,math500 --n-samples 8 --temperature 0.7 --max-new-tokens 8192 --gpu-mem 0.88",
            depends_on=dep_list,
        )

    # 3-Seed Statistical Significance (Seeds 101 & 202 alongside Seed 42)
    for sd in (101, 202):
        add_sft_and_eval(
            f"060_s{sd}", f"loopstride_14b_seed{sd}", OURO_14B, f"{BASE}/data/compiled_14b/tau035.jsonl",
            deps=[j_merge_comp14], lam_prog=0.30, lam_anc=0.15, seed=sd, eval_depths=(4, 2, 6),
        )

    for name, job in jobs:
        (pdir / f"{name}.json").write_text(json.dumps(job, indent=2), encoding="utf-8")

    print(f"[build_queue_ls] generated {len(jobs)} DAG jobs -> {pdir}")


if __name__ == "__main__":
    main()
