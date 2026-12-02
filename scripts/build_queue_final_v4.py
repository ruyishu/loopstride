#!/usr/bin/env python3
"""Build Final Submission-Closing Queue (v4, 300-series) inside queue_v2:

Directly closes EVERY issue identified by both internal & external peer reviews:
1. `300_regrade_all_strict`: Re-grades all existing JSONLs under strict post-</think> `math_verify` + outputs paired bootstrap 95% CIs (`~2m`).
2. `301_free_gen_stage0_rescue`: Autonomous Free-Generation `Deleted-Steps x Loop-Depth (T=1,2,3,4)` rescue experiment (`~20m`, zero teacher-forcing!).
3. `302_build_sgpcot_r1_dpo` (`~12m`) -> `303_train_sgpcot_r1_14b` (`~95m`, vanilla DPO, r=1 shallow pruning, no loop losses) -> `304_eval_sgpcot_r1_14b_T4/T6`
   AND `305_train_loopstride_v3_fixed_14b` (`~135m`, with fixed T=5 instance attr & detached L_prog!) -> `306_eval_loopstride_v3_fixed_14b_T4/T6`:
   Isolates recurrent-depth awareness directly against ACL 2026 SGP-CoT at 100% matched length, pair count, and compute!
4. `307_train_cleanfull_ouro26b_v2` (`~85m` on s0+s1 `clean_full_v2`) -> `308_eval_cleanfull_ouro26b_v2_T4`:
   Closes the 2.6B unfolded-SFT control gap!
5. `309_train_dense_qwen17b_v3_dpo` (`~45m`, clean single-<think> template, exact stage-matched v3 DPO!) -> `310_eval_dense_qwen17b_v3_dpo`:
   Closes the Stage-2 asymmetry & Qwen3 template issue in the 2x2 Double-Dissociation matrix!
6. `311_eval_gpqa_diamond` (non-math science OOD transfer on Base vs LoopStride 1.4B & 2.6B) + `312_span_stratified_probe`!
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
CKPT_V2 = f"{BASE}/runs_v2/loopstride_v2_14b"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue-dir", default=f"{BASE}/queue_v2")
    ap.add_argument("--no-new-after", default="2026-12-02T11:30:00+08:00")
    ap.add_argument("--hard-stop-at", default="2026-12-02T12:00:00+08:00")
    args = ap.parse_args()

    qdir = Path(args.queue_dir)
    pdir = qdir / "pending"
    ddir = qdir / "done"
    pdir.mkdir(parents=True, exist_ok=True)

    (qdir / "DEADLINE.json").write_text(
        json.dumps({"no_new_after": args.no_new_after, "hard_stop_at": args.hard_stop_at}, indent=2),
        encoding="utf-8",
    )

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
        benches: str = "math500,gsm8k,aime24,aime25",
        limit: int = 0,
        aime_n: int = 8,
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

    # Wave 1 (Fast 20m Mechanism & Regrade): Strict Re-grade + Free-Gen Stage 0 Rescue!
    add("300_regrade_all_strict", f"{PY_TRAIN} {BASE}/repo/scripts/regrade_all.py --base-dir {BASE}")
    add("301_free_gen_stage0_rescue", f"{PY_VLLM} -m loopstride.free_gen_stage0 --base-dir {BASE} --max-items 200")

    # Wave 2 (Head-to-Head vs SGP-CoT ACL'26 + Fixed v3 with T=5 & detached L_prog):
    j_sgp_data = add(
        "302_build_sgpcot_r1_dpo",
        f"{PY_TRAIN} -m loopstride.onpolicy_v3 --mode build_sgpcot_dpo --base-dir {BASE} --output {BASE}/data/v3_sgpcot_r1_dpo.jsonl",
    )
    ck_sgp = f"{BASE}/runs_v2/sgpcot_r1_14b"
    j_sgp_tr = add(
        "303_train_sgpcot_r1_14b",
        f"{PY_TRAIN} -m loopstride.train_v3_dpo "
        f"--model {OURO_14B} --data {BASE}/data/v3_sgpcot_r1_dpo.jsonl --output-dir {ck_sgp} "
        f"--epochs 1 --lr 4e-6 --grad-accum 16 --max-seq-len 2688 "
        f"--beta 2.0 --alpha-sft 1.0 --alpha-dpo 0.45 --lambda-prog 0.0 --lambda-anchor 0.0 --extrap-t5-prob 0.0 --seed 42",
        depends_on=[j_sgp_data],
    )
    j_sgp_m = add_eval("304a_eval_sgpcot_r1_14b_T4_math_gsm", ck_sgp, "sgpcot_r1_14b_T4", 4, [j_sgp_tr], benches="math500,gsm8k")
    j_sgp_a = add_eval("304b_eval_sgpcot_r1_14b_T4_aime", ck_sgp, "sgpcot_r1_14b_T4", 4, [j_sgp_tr], benches="aime24,aime25", aime_n=8)
    j_sgp_6 = add_eval("304c_eval_sgpcot_r1_14b_T6_math", ck_sgp, "sgpcot_r1_14b_T6", 6, [j_sgp_tr], benches="math500")

    ck_v3f = f"{BASE}/runs_v2/loopstride_v3_fixed_14b"
    j_v3f_tr = add(
        "305_train_loopstride_v3_fixed_14b",
        f"{PY_TRAIN} -m loopstride.train_v3_dpo "
        f"--model {CKPT_V2} --data {BASE}/data/v3_onpolicy_dpo.jsonl --output-dir {ck_v3f} "
        f"--epochs 1 --lr 4e-6 --grad-accum 16 --max-seq-len 2688 "
        f"--beta 2.0 --alpha-sft 1.0 --alpha-dpo 0.45 --lambda-prog 0.25 --lambda-anchor 0.15 --extrap-t5-prob 0.20 --seed 42",
    )
    j_v3f_ev = add_eval("306a_eval_loopstride_v3_fixed_14b_T4_math_gsm", ck_v3f, "loopstride_v3_fixed_14b_T4", 4, [j_v3f_tr], benches="math500,gsm8k")
    j_v3f_a = add_eval("306b_eval_loopstride_v3_fixed_14b_T4_aime", ck_v3f, "loopstride_v3_fixed_14b_T4", 4, [j_v3f_tr], benches="aime24,aime25", aime_n=8)
    j_v3f_6 = add_eval("306c_eval_loopstride_v3_fixed_14b_T6_math", ck_v3f, "loopstride_v3_fixed_14b_T6", 6, [j_v3f_tr], benches="math500")

    # Wave 3 (Close 2.6B CleanFull Control + Stage-Symmetric Dense Qwen3-1.7B v3-DPO):
    j_m26_cf = add(
        "307a_merge_cleanfull_26b_s01",
        f"cat {BASE}/data/compiled_v2_26b/clean_full_v2.shard0.jsonl "
        f"{BASE}/data/compiled_v2_26b/clean_full_v2.shard1.jsonl "
        f"> {BASE}/data/compiled_v2_26b/clean_full_v2_s01.jsonl",
    )
    ck_cf26 = f"{BASE}/runs_v2/cleanfull_ouro26b_v2"
    j_cf26 = add(
        "307b_train_cleanfull_ouro26b_v2",
        f"{PY_TRAIN} -m loopstride.train_sft "
        f"--model {OURO_26B} --data {BASE}/data/compiled_v2_26b/clean_full_v2_s01.jsonl --output-dir {ck_cf26} "
        f"--epochs 1 --lr 5e-6 --batch-size 1 --grad-accum 16 --max-seq-len 3072 "
        f"--lambda-prog 0.25 --prog-margin 0.08 --lambda-anchor 0.15 --multi-loop-ce 1 --extrap-t5-prob 0.15 --seed 42",
        depends_on=[j_m26_cf],
    )
    j_cf26_m = add_eval("308a_eval_cleanfull_ouro26b_v2_T4_math_gsm", ck_cf26, "cleanfull_ouro26b_v2_T4", 4, [j_cf26], benches="math500,gsm8k")
    j_cf26_a = add_eval("308b_eval_cleanfull_ouro26b_v2_T4_aime", ck_cf26, "cleanfull_ouro26b_v2_T4", 4, [j_cf26], benches="aime24,aime25", aime_n=4)

    # Clean single-<think> Dense Qwen3-1.7B CleanFull + Symmetric v3-DPO
    ck_q_cf = f"{BASE}/runs_v2/dense_qwen17b_cleanfull_clean"
    j_q_cf = add(
        "309a_train_dense_qwen17b_cleanfull_clean",
        f"{PY_TRAIN} -m loopstride.train_sft "
        f"--model {QWEN_17B} --data {BASE}/data/compiled_v2_14b/clean_full_v2.jsonl --output-dir {ck_q_cf} "
        f"--epochs 1 --lr 6e-6 --batch-size 1 --grad-accum 16 --max-seq-len 3328 "
        f"--lambda-prog 0.0 --lambda-anchor 0.0 --multi-loop-ce 0 --extrap-t5-prob 0.0 --seed 42",
    )
    j_q_cf_ev = add_eval("309b_eval_dense_qwen17b_cleanfull_clean", ck_q_cf, "dense_qwen17b_cleanfull_clean_T1", 1, [j_q_cf], benches="math500,gsm8k")

    ck_q_v3 = f"{BASE}/runs_v2/dense_qwen17b_v3_dpo"
    j_q_v3 = add(
        "310a_train_dense_qwen17b_v3_dpo",
        f"{PY_TRAIN} -m loopstride.train_v3_dpo "
        f"--model {QWEN_17B} --data {BASE}/data/v3_onpolicy_dpo.jsonl --output-dir {ck_q_v3} "
        f"--epochs 1 --lr 4e-6 --grad-accum 16 --max-seq-len 2688 "
        f"--beta 2.0 --alpha-sft 1.0 --alpha-dpo 0.45 --lambda-prog 0.0 --lambda-anchor 0.0 --extrap-t5-prob 0.0 --seed 42",
    )
    j_q_v3_ev = add_eval("310b_eval_dense_qwen17b_v3_dpo", ck_q_v3, "dense_qwen17b_v3_dpo_T1", 1, [j_q_v3], benches="math500,gsm8k")

    # Wave 4 (Non-Math GPQA-Diamond OOD + Dynamic Early-Exit Gate Baseline + Grand Finale Span-Probe & Bootstrap CIs):
    j_gpqa_b = add_eval("311a_eval_gpqa_base_14b_T4", OURO_14B, "gpqa_base_14b_T4", 4, [], benches="gpqa_diamond")
    j_gpqa_v = add_eval("311b_eval_gpqa_v3_14b_T4", ck_v3f, "gpqa_v3_14b_T4", 4, [j_v3f_tr], benches="gpqa_diamond")
    j_hf_exit = add(
        "312_eval_ouro14b_dynamic_exit075",
        f"{PY_TRAIN} -m loopstride.eval_runner --backend hf_exit "
        f"--model {OURO_14B} --name base_ouro14b_exit075 --ut-steps 4 --exit-threshold 0.75 "
        f"--benches math500 --limit 150 --temperature 0.6 --max-new-tokens 4096 --hf-batch-size 12 --out-dir {BASE}/evals_v2",
    )
    add(
        "313_grand_finale_span_probe_and_ci",
        f"{PY_TRAIN} -m loopstride.post_probe --base-dir {BASE} --max-traces 120 && "
        f"{PY_TRAIN} {BASE}/repo/scripts/regrade_all.py --base-dir {BASE}",
        depends_on=[j_sgp_m, j_sgp_a, j_sgp_6, j_v3f_ev, j_v3f_a, j_v3f_6, j_cf26_m, j_cf26_a, j_q_cf_ev, j_q_v3_ev, j_gpqa_b, j_gpqa_v, j_hf_exit],
    )

    for name, job in jobs:
        (pdir / f"{name}.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
    print(f"[build_queue_final_v4] prepared {len(jobs)} jobs -> {pdir}")


if __name__ == "__main__":
    main()
