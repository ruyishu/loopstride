#!/usr/bin/env python3
"""Build `queue_v6_acl` Complete Audit-Proof ACL 2027 Experiment DAG across 4x NVIDIA L20 GPUs (LA:0, LB:0, LC:0, LC:1).

Priority-ordered waves (`010_...` -> `099_...`):
- `010`: Physical `vLLM + HF` layer-call proof for `T in {1, 2, 3, 4, 6}` + exact matched SFT IDs (`1.4B` & `2.6B`).
- `015`: Finish the 4 un-run `v5` `509c-f` evaluations (`loopdiff_direct_14b` vs `sgp_delta1_direct_14b` at `T=4, 6`).
- `020`: Zero-Leakage `MATH-Train` (`0` test-set overlap!) Stage-0 Causal Free-Generation (`T=1,2,3,4` on `1.4B`, `T=1,2,4` on `2.6B`)
         using fixed Peak-6 Bottleneck Counterfactual Jump + ascending `delta4` compiler.
- `030`: Unconstrained (`max_new_tokens=16384`, deterministic `temp=0.0`, full `GSM8K-1319` + `MATH-500`) Main Evaluations
         + Inference-Only Compression Baselines (`Concise Prompt` & `s1-style Budget-Forcing @2048/@4096`).
- `040`: Unconstrained (`max_new_tokens=16384`, uniform `N=8` on `AIME24/25` + `N=4` on `MATH-500`, `seed=42`) Multi-Sample Evaluations
         + Midway ACL Master Table build (`049_midway_acl_tables`).
- `050`: Zero-Confound Same-Backbone `Ouro (T=1 Single-Pass vs T=4 4-Loop) x (CleanFull vs Stride)` Pure-CE Causal 2x2 (`1.4B` & `2.6B`).
- `060`: Multi-Seed Training Variance (`seed=101, 202` in addition to `seed=42`) on `Ouro-2.6B` Matched SFT (`CleanFull` vs `LoopStride`).
- `099`: Final strict `math_verify` regrade + `ACL_MAIN_TABLES_AND_STATS.md` + `ZERO_CONTAMINATION` + span probe.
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue-dir", default=f"{BASE}/queue_v6_acl")
    args = ap.parse_args()

    qdir = Path(args.queue_dir)
    for sub in ("pending", "claims", "done", "failed", "logs", "workers"):
        (qdir / sub).mkdir(parents=True, exist_ok=True)

    (qdir / "DEADLINE.json").write_text(
        json.dumps(
            {
                "no_new_after": "2026-12-15T23:50:00+08:00",
                "hard_stop_at": "2026-12-16T06:00:00+08:00",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    jobs: list[tuple[str, dict]] = []

    def add(name: str, cmd: str, depends_on: list[str] | None = None) -> str:
        jobs.append((name, {"name": name, "cmd": cmd, "depends_on": depends_on or []}))
        return name

    def add_sharded_eval(
        prefix: str,
        model_path: str,
        eval_tag: str,
        ut_steps: int,
        benches: str,
        max_new: int = 16384,
        temp: float = 0.0,
        n_samples: int = 1,
        aime_n: int = 1,
        num_shards: int = 1,
        prompt_style: str = "default",
        budget_force: int = 0,
        gsm_limit: int = 0,
        deps: list[str] | None = None,
    ) -> str:
        base_flags = (
            f"--backend vllm --model {model_path} --name {eval_tag} --ut-steps {ut_steps} "
            f"--benches {benches} --limit 0 --gsm-limit {gsm_limit} "
            f"--n-samples {n_samples} --aime-samples {aime_n} --temperature {temp} "
            f"--max-new-tokens {max_new} --seed 42 --prompt-style {prompt_style} "
            f"--budget-force {budget_force} --out-dir {BASE}/evals_v2 --gpu-mem 0.88"
        )
        if num_shards <= 1:
            return add(prefix, f"{PY_VLLM} -m loopstride.eval_runner {base_flags}", depends_on=deps)

        shard_jobs = []
        for s_id in range(num_shards):
            shard_jobs.append(
                add(
                    f"{prefix}_s{s_id}",
                    f"{PY_VLLM} -m loopstride.eval_runner {base_flags} --num-shards {num_shards} --shard-id {s_id}",
                    depends_on=deps,
                )
            )
        return add(
            f"{prefix}_merge",
            f"{PY_TRAIN} -m loopstride.eval_runner {base_flags} --num-shards {num_shards} --merge-shards",
            depends_on=shard_jobs,
        )

    # =========================================================================
    # WAVE A (010 - 020): Verification, v5 Closeout, & Zero-Leakage Train-Split Stage-0
    # =========================================================================
    j_ver = add("010a_verify_vllm_loops", f"{PY_VLLM} {BASE}/repo/scripts/verify_vllm_loops.py --base-dir {BASE}")
    j_ids = add("010b_match_sft_ids_all", f"{PY_TRAIN} {BASE}/repo/scripts/prepare_v5_matched_data.py --mode match_sft_ids --base-dir {BASE}")

    # Close out the 4 un-run 509c-f evaluations on already-trained checkpoints
    ck_ld_dir = f"{BASE}/runs_v2/loopdiff_direct_14b"
    ck_r1_dir = f"{BASE}/runs_v2/sgp_delta1_direct_14b"
    j_509c = add_sharded_eval("015a_eval_loopdiff_direct_14b_T4", ck_ld_dir, "loopdiff_direct_14b_T4", 4, "math500,gsm8k", max_new=6144, temp=0.6, gsm_limit=500)
    j_509d = add_sharded_eval("015b_eval_sgp_delta1_direct_14b_T4", ck_r1_dir, "sgp_delta1_direct_14b_T4", 4, "math500,gsm8k", max_new=6144, temp=0.6, gsm_limit=500)
    j_509e = add_sharded_eval("015c_eval_loopdiff_direct_14b_T6", ck_ld_dir, "loopdiff_direct_14b_T6", 6, "math500", max_new=6144, temp=0.6)
    j_509f = add_sharded_eval("015d_eval_sgp_delta1_direct_14b_T6", ck_r1_dir, "sgp_delta1_direct_14b_T6", 6, "math500", max_new=6144, temp=0.6)

    # Zero-Leakage MATH-Train Stage-0 with Fixed Bottleneck-Jump Compiler
    s0_probes = f"{BASE}/data/stage0_v6_mathtrain_probes.jsonl"
    s0_raw = f"{BASE}/evals_v2/_stage0_v6_raw"
    j_s0_roll = add(
        "020a_s0_roll_mathtrain",
        f"{PY_VLLM} -m loopstride.free_gen_stage0 --mode roll_mathtrain --base-dir {BASE} --raw-dir {s0_raw} --max-items 160",
    )
    j_s0_bld = add(
        "020b_s0_build_probes_v6",
        f"{PY_TRAIN} -m loopstride.free_gen_stage0 --mode build_probes --probe-source math_train "
        f"--base-dir {BASE} --raw-dir {s0_raw} --probes-path {s0_probes} --max-items 160",
        depends_on=[j_s0_roll],
    )
    s0_ev_jobs = []
    for t in (1, 2, 3, 4):
        s0_ev_jobs.append(
            add(
                f"020c_s0_ouro14b_T{t}",
                f"{PY_VLLM} -m loopstride.free_gen_stage0 --mode eval_vllm --base-dir {BASE} "
                f"--probes-path {s0_probes} --raw-dir {s0_raw} --model {OURO_14B} --model-tag Ouro-1.4B --ut-steps {t}",
                depends_on=[j_s0_bld],
            )
        )
    for t in (1, 2, 4):
        s0_ev_jobs.append(
            add(
                f"020d_s0_ouro26b_T{t}",
                f"{PY_VLLM} -m loopstride.free_gen_stage0 --mode eval_vllm --base-dir {BASE} "
                f"--probes-path {s0_probes} --raw-dir {s0_raw} --model {OURO_26B} --model-tag Ouro-2.6B --ut-steps {t}",
                depends_on=[j_s0_bld],
            )
        )
    j_s0_ana = add(
        "020z_s0_analyze_v6",
        f"{PY_TRAIN} -m loopstride.free_gen_stage0 --mode analyze --base-dir {BASE} "
        f"--probes-path {s0_probes} --raw-dir {s0_raw} --report-tag V6_MATHTRAIN",
        depends_on=s0_ev_jobs,
    )

    # =========================================================================
    # WAVE B (030 - 049): Unconstrained 16k Main Evals + Full GSM8K-1319 + Baselines
    # =========================================================================
    ck_26_cf = f"{BASE}/runs_v2/cleanfull_ouro26b_matched"
    ck_26_ls = f"{BASE}/runs_v2/loopstride_ouro26b_matched"
    ck_14_cf = f"{BASE}/runs_v2/cleanfull_ouro14b_v2"
    ck_14_ls = f"{BASE}/runs_v2/loopstride_v2_14b"
    ck_14_dir = f"{BASE}/runs_v2/loopstride_direct_14b"
    ck_14_sgp = f"{BASE}/runs_v2/sgpcot_r1_14b"
    ck_14_psgp = f"{BASE}/runs_v2/pure_sgpcot_r1_14b"

    wave_b_deps = []
    # 030: Unconstrained B=16384 Greedy (temp=0.0) on MATH-500 + FULL GSM8K (1319 items, gsm_limit=0!)
    wave_b_deps.append(add_sharded_eval("030a_26b_cf_B16k_g0", ck_26_cf, "cleanfull_ouro26b_matched_T4_B16k_g0", 4, "math500,gsm8k", max_new=16384, temp=0.0, num_shards=2))
    wave_b_deps.append(add_sharded_eval("030b_26b_ls_B16k_g0", ck_26_ls, "loopstride_ouro26b_matched_T4_B16k_g0", 4, "math500,gsm8k", max_new=16384, temp=0.0, num_shards=2))
    wave_b_deps.append(add_sharded_eval("030c_26b_base_B16k_g0", OURO_26B, "base_ouro26b_T4_B16k_g0", 4, "math500,gsm8k", max_new=16384, temp=0.0, num_shards=2))

    wave_b_deps.append(add_sharded_eval("031a_14b_base_B16k_g0", OURO_14B, "base_ouro14b_T4_B16k_g0", 4, "math500,gsm8k", max_new=16384, temp=0.0, num_shards=1))
    wave_b_deps.append(add_sharded_eval("031b_14b_cf_B16k_g0", ck_14_cf, "cleanfull_ouro14b_T4_B16k_g0", 4, "math500,gsm8k", max_new=16384, temp=0.0, num_shards=1))
    wave_b_deps.append(add_sharded_eval("031c_14b_ls_B16k_g0", ck_14_ls, "loopstride_v2_14b_T4_B16k_g0", 4, "math500,gsm8k", max_new=16384, temp=0.0, num_shards=1))
    wave_b_deps.append(add_sharded_eval("031d_14b_dir_B16k_g0", ck_14_dir, "loopstride_direct_14b_T4_B16k_g0", 4, "math500,gsm8k", max_new=16384, temp=0.0, num_shards=1))
    wave_b_deps.append(add_sharded_eval("031e_14b_sgp_B16k_g0", ck_14_sgp, "sgpcot_r1_14b_T4_B16k_g0", 4, "math500", max_new=16384, temp=0.0, num_shards=1))
    wave_b_deps.append(add_sharded_eval("031f_14b_psgp_B16k_g0", ck_14_psgp, "pure_sgpcot_r1_14b_T4_B16k_g0", 4, "math500", max_new=16384, temp=0.0, num_shards=1))

    # 035: Inference-Only Compression Baselines (Concise Prompting & s1-Style Budget-Forcing @2048/@4096)
    wave_b_deps.append(add_sharded_eval("035a_14b_base_concise", OURO_14B, "base_ouro14b_concise_T4", 4, "math500", max_new=16384, temp=0.0, prompt_style="concise"))
    wave_b_deps.append(add_sharded_eval("035b_14b_cf_concise", ck_14_cf, "cleanfull_ouro14b_concise_T4", 4, "math500", max_new=16384, temp=0.0, prompt_style="concise"))
    wave_b_deps.append(add_sharded_eval("035c_26b_base_concise", OURO_26B, "base_ouro26b_concise_T4", 4, "math500", max_new=16384, temp=0.0, prompt_style="concise", num_shards=4))
    wave_b_deps.append(add_sharded_eval("035d_26b_cf_concise", ck_26_cf, "cleanfull_ouro26b_concise_T4", 4, "math500", max_new=16384, temp=0.0, prompt_style="concise", num_shards=4))

    wave_b_deps.append(add_sharded_eval("036a_14b_base_bf2048", OURO_14B, "base_ouro14b_bf2048_T4", 4, "math500", max_new=2048, temp=0.0, budget_force=2048))
    wave_b_deps.append(add_sharded_eval("036b_14b_cf_bf2048", ck_14_cf, "cleanfull_ouro14b_bf2048_T4", 4, "math500", max_new=2048, temp=0.0, budget_force=2048))
    wave_b_deps.append(add_sharded_eval("036c_26b_cf_bf2048", ck_26_cf, "cleanfull_ouro26b_bf2048_T4", 4, "math500", max_new=2048, temp=0.0, budget_force=2048))
    wave_b_deps.append(add_sharded_eval("036d_26b_cf_bf4096", ck_26_cf, "cleanfull_ouro26b_bf4096_T4", 4, "math500", max_new=4096, temp=0.0, budget_force=4096))

    # 040: Unconstrained B=16384 Multi-Sample: Uniform N=8 on AIME24+25 & N=4 on 2.6B MATH-500
    wave_b_deps.append(add_sharded_eval("040a_26b_cf_aime8", ck_26_cf, "cleanfull_ouro26b_matched_T4_B16k_aime8", 4, "aime24,aime25", max_new=16384, temp=0.6, n_samples=8, aime_n=8, num_shards=4))
    wave_b_deps.append(add_sharded_eval("040b_26b_ls_aime8", ck_26_ls, "loopstride_ouro26b_matched_T4_B16k_aime8", 4, "aime24,aime25", max_new=16384, temp=0.6, n_samples=8, aime_n=8, num_shards=4))
    wave_b_deps.append(add_sharded_eval("040c_26b_base_aime8", OURO_26B, "base_ouro26b_T4_B16k_aime8", 4, "aime24,aime25", max_new=16384, temp=0.6, n_samples=8, aime_n=8, num_shards=4))

    wave_b_deps.append(add_sharded_eval("041a_14b_base_aime8", OURO_14B, "base_ouro14b_T4_B16k_aime8", 4, "aime24,aime25", max_new=16384, temp=0.6, n_samples=8, aime_n=8, num_shards=2))
    wave_b_deps.append(add_sharded_eval("041b_14b_cf_aime8", ck_14_cf, "cleanfull_ouro14b_T4_B16k_aime8", 4, "aime24,aime25", max_new=16384, temp=0.6, n_samples=8, aime_n=8, num_shards=2))
    wave_b_deps.append(add_sharded_eval("041c_14b_ls_aime8", ck_14_ls, "loopstride_v2_14b_T4_B16k_aime8", 4, "aime24,aime25", max_new=16384, temp=0.6, n_samples=8, aime_n=8, num_shards=2))
    wave_b_deps.append(add_sharded_eval("041d_14b_dir_aime8", ck_14_dir, "loopstride_direct_14b_T4_B16k_aime8", 4, "aime24,aime25", max_new=16384, temp=0.6, n_samples=8, aime_n=8, num_shards=2))

    wave_b_deps.append(add_sharded_eval("042a_26b_cf_math_n4", ck_26_cf, "cleanfull_ouro26b_matched_T4_B16k_n4", 4, "math500", max_new=16384, temp=0.6, n_samples=4, num_shards=4))
    wave_b_deps.append(add_sharded_eval("042b_26b_ls_math_n4", ck_26_ls, "loopstride_ouro26b_matched_T4_B16k_n4", 4, "math500", max_new=16384, temp=0.6, n_samples=4, num_shards=4))

    j_mid_audit = add(
        "049_midway_acl_tables",
        f"{PY_TRAIN} {BASE}/repo/scripts/regrade_all.py --base-dir {BASE} && "
        f"{PY_TRAIN} {BASE}/repo/scripts/audit_acl_tables.py --base-dir {BASE}",
        depends_on=[j_ver, j_509c, j_509d, j_509e, j_509f, j_s0_ana] + wave_b_deps,
    )

    # =========================================================================
    # WAVE C1 (050 - 055): Zero-Confound Same-Backbone Ouro (T=1 vs T=4) Pure-CE 2x2
    # =========================================================================
    purece_evals = []
    # 1.4B Same-Backbone 2x2 (4,874 matched IDs, identical Pure-CE objective!)
    for ut in (1, 4):
        for arm, dfile in [
            ("cleanfull", f"{BASE}/data/compiled_v2_14b/clean_full_v2.jsonl"),
            ("stride", f"{BASE}/data/compiled_v2_14b/loopstride_v2.jsonl"),
        ]:
            ck = f"{BASE}/runs_v2/ouro14b_purece_T{ut}_{arm}"
            j_tr = add(
                f"050_tr_ouro14b_purece_T{ut}_{arm}",
                f"{PY_TRAIN} -m loopstride.train_sft --model {OURO_14B} --data {dfile} "
                f"--filter-ids-file {BASE}/data/matched_14b_ids_4096.json --output-dir {ck} "
                f"--ut-steps {ut} --epochs 1 --lr 6e-6 --batch-size 1 --grad-accum 16 --max-seq-len 4096 "
                f"--lambda-prog 0.0 --lambda-anchor 0.0 --multi-loop-ce 0 --extrap-t5-prob 0.0 --seed 42",
                depends_on=[j_ids],
            )
            purece_evals.append(
                add_sharded_eval(
                    f"051_ev_ouro14b_purece_T{ut}_{arm}",
                    ck,
                    f"ouro14b_purece_T{ut}_{arm}_eval",
                    ut,
                    "math500,gsm8k",
                    max_new=16384,
                    temp=0.0,
                    num_shards=1,
                    deps=[j_tr],
                )
            )

    # 2.6B Same-Backbone 2x2 (2,428 matched IDs, identical Pure-CE objective! Also ablates Aux-Losses at T=4!)
    for ut in (1, 4):
        for arm, dfile in [
            ("cleanfull", f"{BASE}/data/compiled_v2_26b/clean_full_v2_s01.jsonl"),
            ("stride", f"{BASE}/data/compiled_v2_26b/loopstride_v2_s01.jsonl"),
        ]:
            ck = f"{BASE}/runs_v2/ouro26b_purece_T{ut}_{arm}"
            j_tr = add(
                f"052_tr_ouro26b_purece_T{ut}_{arm}",
                f"{PY_TRAIN} -m loopstride.train_sft --model {OURO_26B} --data {dfile} "
                f"--filter-ids-file {BASE}/data/matched_26b_ids_4096.json --output-dir {ck} "
                f"--ut-steps {ut} --epochs 1 --lr 5e-6 --batch-size 1 --grad-accum 16 --max-seq-len 4096 "
                f"--lambda-prog 0.0 --lambda-anchor 0.0 --multi-loop-ce 0 --extrap-t5-prob 0.0 --seed 42",
                depends_on=[j_ids],
            )
            purece_evals.append(
                add_sharded_eval(
                    f"053_ev_ouro26b_purece_T{ut}_{arm}",
                    ck,
                    f"ouro26b_purece_T{ut}_{arm}_eval",
                    ut,
                    "math500,gsm8k",
                    max_new=16384,
                    temp=0.0,
                    num_shards=(1 if ut == 1 else 4),
                    deps=[j_tr],
                )
            )

    # =========================================================================
    # WAVE C2 (060 - 065): Multi-Seed Training Variance (seed=101, 202 on 2.6B Matched)
    # =========================================================================
    seed_evals = []
    for sd in (101, 202):
        for arm, dfile in [
            ("cleanfull", f"{BASE}/data/compiled_v2_26b/clean_full_v2_s01.jsonl"),
            ("loopstride", f"{BASE}/data/compiled_v2_26b/loopstride_v2_s01.jsonl"),
        ]:
            ck = f"{BASE}/runs_v2/{arm}_ouro26b_matched_s{sd}"
            j_tr = add(
                f"060_tr_{arm}_ouro26b_s{sd}",
                f"{PY_TRAIN} -m loopstride.train_sft --model {OURO_26B} --data {dfile} "
                f"--filter-ids-file {BASE}/data/matched_26b_ids_4096.json --output-dir {ck} "
                f"--ut-steps 4 --epochs 1 --lr 5e-6 --batch-size 1 --grad-accum 16 --max-seq-len 4096 "
                f"--lambda-prog 0.25 --lambda-anchor 0.15 --multi-loop-ce 1 --extrap-t5-prob 0.15 --seed {sd}",
                depends_on=[j_ids],
            )
            seed_evals.append(
                add_sharded_eval(
                    f"061_ev_{arm}_ouro26b_s{sd}",
                    ck,
                    f"{arm}_ouro26b_matched_s{sd}_eval",
                    4,
                    "math500,gsm8k",
                    max_new=16384,
                    temp=0.0,
                    num_shards=4,
                    deps=[j_tr],
                )
            )

    # =========================================================================
    # GRAND FINALE (099): Full Regrade + Master ACL Tables + Span Probe
    # =========================================================================
    add(
        "099_final_acl_tables_and_probe",
        f"{PY_TRAIN} {BASE}/repo/scripts/regrade_all.py --base-dir {BASE} && "
        f"{PY_TRAIN} {BASE}/repo/scripts/audit_acl_tables.py --base-dir {BASE} && "
        f"{PY_TRAIN} -m loopstride.post_probe --base-dir {BASE} --max-traces 120",
        depends_on=[j_mid_audit] + purece_evals + seed_evals,
    )

    for name, j in jobs:
        (qdir / "pending" / f"{name}.json").write_text(json.dumps(j, indent=2), encoding="utf-8")

    print(f"[launch_v6_acl] wrote {len(jobs)} jobs to {qdir}/pending!", flush=True)


if __name__ == "__main__":
    main()
