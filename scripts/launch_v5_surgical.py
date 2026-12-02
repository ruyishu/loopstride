#!/usr/bin/env python3
"""Build `queue_v5` Surgical Audit-Closing DAG across 4x NVIDIA L20 GPUs (LA, LB, LC0, LC1):

1. `500_verify_vllm_loops`: Physical `OuroDecoderLayer.forward` call-count proof for `T=2, 4, 6` in `ouro_vllm`.
2. `501 -> 502a..502f -> 503`: Zero-Leakage 4-Condition Stage-0 Free-Generation (`Full` / `LoopDiff (Δ1−Δ4)` / `Shallow-r1 (Δ1)` / `Uniform`)
   across `Ouro-1.4B` (`T=1,2,3,4`) & `Ouro-2.6B` (`T=2,4`) with full JSONL persistence + `B=10,000` DiD interaction & McNemar tests!
3. `504 -> 505/506`: Exact Matched-Problem-ID (`max_seq_len=4096`, 0 length-filtering confound!) controls:
   - `Ouro-2.6B`: `CleanFull-2.6B-Matched` vs `LoopStride-2.6B-Matched` (`MATH-500, GSM8K, AIME24/25`)
   - `Dense Qwen3-1.7B`: `CleanFull-Matched` vs `Stride-Matched` (pure SFT vs SFT, identical hyperparams & problem IDs!)
4. `507 -> 508..511`: Upgraded `LoopDiff (Δ1−Δ4 + CumCheck)` vs `SGP-Style (Δ1)` 1.4B clean head-to-head (`max_seq_len=3584 --no-trunc-rejected`):
   - Pure Offline pair (`loopdiff_off_14b` vs `sgp_delta1_off_14b`, 0% on-policy!) evaluated at `T=4` & `T=6`
   - Shared On-Policy pair (`loopdiff_direct_14b` vs `sgp_delta1_direct_14b`, 100% shared un-truncated data!) evaluated at `T=4` & `T=6`
5. `512_v5_grand_finale`: Regrades all JSONLs (`B=10,000` Phipson-Smyth + exact McNemar + fixed GPQA parser) + updates span probe!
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue-dir", default=f"{BASE}/queue_v5")
    args = ap.parse_args()

    qdir = Path(args.queue_dir)
    for sub in ("pending", "claims", "done", "failed", "logs", "workers"):
        (qdir / sub).mkdir(parents=True, exist_ok=True)

    (qdir / "DEADLINE.json").write_text(
        json.dumps(
            {
                "no_new_after": "2026-12-02T23:30:00+08:00",
                "hard_stop_at": "2026-12-02T23:55:00+08:00",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    jobs: list[tuple[str, dict]] = []

    def add(name: str, cmd: str, depends_on: list[str] | None = None) -> str:
        jobs.append((name, {"name": name, "cmd": cmd, "depends_on": depends_on or []}))
        return name

    def add_eval(job_name: str, model_path: str, eval_tag: str, ut_steps: int, deps: list[str], benches: str, aime_n: int = 4) -> str:
        return add(
            job_name,
            f"{PY_VLLM} -m loopstride.eval_runner --backend vllm "
            f"--model {model_path} --name {eval_tag} --ut-steps {ut_steps} "
            f"--benches {benches} --limit 0 --gsm-limit 500 "
            f"--aime-samples {aime_n} --temperature 0.6 --max-new-tokens 6144 "
            f"--out-dir {BASE}/evals_v2 --gpu-mem 0.88",
            depends_on=deps,
        )

    # 0. Physical vLLM T=2,4,6 layer-call proof + immediate regrade of existing 119 JSONLs (updates GPQA & B=10,000 McNemar immediately!)
    j_vllm_chk = add("500a_verify_vllm_loops", f"{PY_VLLM} {BASE}/repo/scripts/verify_vllm_loops.py")
    j_rg_init = add("500b_regrade_existing_strict", f"{PY_TRAIN} {BASE}/repo/scripts/regrade_all.py --base-dir {BASE}")

    # 1. Zero-Leakage 4-Condition Stage-0 Free-Generation (`Full` / `LoopDiff` / `Shallow-r1` / `Uniform`)
    j_s0_build = add(
        "501_build_stage0_v5_probes",
        f"{PY_TRAIN} -m loopstride.free_gen_stage0 --mode build_probes --base-dir {BASE} --max-items 170",
    )
    s0_evals = []
    for t in (1, 2, 3, 4):
        s0_evals.append(
            add(
                f"502_s0_ouro14b_T{t}",
                f"{PY_VLLM} -m loopstride.free_gen_stage0 --mode eval_vllm --base-dir {BASE} "
                f"--model {OURO_14B} --model-tag Ouro-1.4B --ut-steps {t}",
                depends_on=[j_s0_build],
            )
        )
    for t in (2, 4):
        s0_evals.append(
            add(
                f"502_s0_ouro26b_T{t}",
                f"{PY_VLLM} -m loopstride.free_gen_stage0 --mode eval_vllm --base-dir {BASE} "
                f"--model {OURO_26B} --model-tag Ouro-2.6B --ut-steps {t}",
                depends_on=[j_s0_build],
            )
        )
    j_s0_ana = add(
        "503_analyze_stage0_v5",
        f"{PY_TRAIN} -m loopstride.free_gen_stage0 --mode analyze --base-dir {BASE}",
        depends_on=s0_evals,
    )

    # 2. Exact Matched-ID SFT Controls (`max_seq_len=4096`, ZERO dropped problems!)
    j_match_ids = add(
        "504_match_sft_ids_4096",
        f"{PY_TRAIN} {BASE}/repo/scripts/prepare_v5_matched_data.py --mode match_sft_ids --base-dir {BASE}",
    )

    # 2a. Dense Qwen3-1.7B Pure SFT vs SFT Matched Control (`max_seq_len=4096`)
    ck_qw_cf = f"{BASE}/runs_v2/dense_qwen17b_cleanfull_matched"
    ck_qw_ls = f"{BASE}/runs_v2/dense_qwen17b_stride_matched"
    j_qw_cf = add(
        "505a_train_dense_qwen17b_cleanfull_matched",
        f"{PY_TRAIN} -m loopstride.train_sft --model {QWEN_17B} "
        f"--data {BASE}/data/compiled_v2_14b/clean_full_v2.jsonl --filter-ids-file {BASE}/data/matched_qwen17b_ids_4096.json "
        f"--output-dir {ck_qw_cf} --epochs 1 --lr 6e-6 --batch-size 1 --grad-accum 16 --max-seq-len 4096 "
        f"--lambda-prog 0.0 --lambda-anchor 0.0 --multi-loop-ce 0 --extrap-t5-prob 0.0 --seed 42",
        depends_on=[j_match_ids],
    )
    j_qw_ls = add(
        "505b_train_dense_qwen17b_stride_matched",
        f"{PY_TRAIN} -m loopstride.train_sft --model {QWEN_17B} "
        f"--data {BASE}/data/compiled_v2_14b/loopstride_v2.jsonl --filter-ids-file {BASE}/data/matched_qwen17b_ids_4096.json "
        f"--output-dir {ck_qw_ls} --epochs 1 --lr 6e-6 --batch-size 1 --grad-accum 16 --max-seq-len 4096 "
        f"--lambda-prog 0.0 --lambda-anchor 0.0 --multi-loop-ce 0 --extrap-t5-prob 0.0 --seed 42",
        depends_on=[j_match_ids],
    )
    j_qw_cf_ev = add_eval("505c_eval_dense_qwen17b_cleanfull_matched", ck_qw_cf, "dense_qwen17b_cleanfull_matched_T1", 1, [j_qw_cf], "math500,gsm8k")
    j_qw_ls_ev = add_eval("505d_eval_dense_qwen17b_stride_matched", ck_qw_ls, "dense_qwen17b_stride_matched_T1", 1, [j_qw_ls], "math500,gsm8k")

    # 2b. Ouro-2.6B Matched-ID Control (`max_seq_len=4096`, identical question IDs!)
    ck_26_cf = f"{BASE}/runs_v2/cleanfull_ouro26b_matched"
    ck_26_ls = f"{BASE}/runs_v2/loopstride_ouro26b_matched"
    j_26_cf = add(
        "506a_train_cleanfull_ouro26b_matched",
        f"{PY_TRAIN} -m loopstride.train_sft --model {OURO_26B} "
        f"--data {BASE}/data/compiled_v2_26b/clean_full_v2_s01.jsonl --filter-ids-file {BASE}/data/matched_26b_ids_4096.json "
        f"--output-dir {ck_26_cf} --ut-steps 4 --epochs 1 --lr 5e-6 --batch-size 1 --grad-accum 16 --max-seq-len 4096 "
        f"--lambda-prog 0.25 --lambda-anchor 0.15 --multi-loop-ce 1 --extrap-t5-prob 0.15 --seed 42",
        depends_on=[j_match_ids],
    )
    j_26_ls = add(
        "506b_train_loopstride_ouro26b_matched",
        f"{PY_TRAIN} -m loopstride.train_sft --model {OURO_26B} "
        f"--data {BASE}/data/compiled_v2_26b/loopstride_v2_s01.jsonl --filter-ids-file {BASE}/data/matched_26b_ids_4096.json "
        f"--output-dir {ck_26_ls} --ut-steps 4 --epochs 1 --lr 5e-6 --batch-size 1 --grad-accum 16 --max-seq-len 4096 "
        f"--lambda-prog 0.25 --lambda-anchor 0.15 --multi-loop-ce 1 --extrap-t5-prob 0.15 --seed 42",
        depends_on=[j_match_ids],
    )
    j_26_cf_m = add_eval("506c_eval_cleanfull_ouro26b_matched_math_gsm", ck_26_cf, "cleanfull_ouro26b_matched_T4", 4, [j_26_cf], "math500,gsm8k")
    j_26_ls_m = add_eval("506d_eval_loopstride_ouro26b_matched_math_gsm", ck_26_ls, "loopstride_ouro26b_matched_T4", 4, [j_26_ls], "math500,gsm8k")
    j_26_cf_a = add_eval("506e_eval_cleanfull_ouro26b_matched_aime", ck_26_cf, "cleanfull_ouro26b_matched_T4", 4, [j_26_cf], "aime24,aime25", aime_n=4)
    j_26_ls_a = add_eval("506f_eval_loopstride_ouro26b_matched_aime", ck_26_ls, "loopstride_ouro26b_matched_T4", 4, [j_26_ls], "aime24,aime25", aime_n=4)

    # 3. Upgraded `LoopDiff (Δ1−Δ4 + CumCheck)` vs `SGP-Style (Δ1)` 1.4B Clean Ablation (`max_seq_len=3584 --no-trunc-rejected`)
    j_c0 = add(
        "507a_compile_loopdiff_s0",
        f"{PY_TRAIN} {BASE}/repo/scripts/prepare_v5_matched_data.py --mode compile_loopdiff_shard --base-dir {BASE} --shard-id 0 --num-shards 2 --target-per-shard 750",
    )
    j_c1 = add(
        "507b_compile_loopdiff_s1",
        f"{PY_TRAIN} {BASE}/repo/scripts/prepare_v5_matched_data.py --mode compile_loopdiff_shard --base-dir {BASE} --shard-id 1 --num-shards 2 --target-per-shard 750",
    )
    j_cm = add(
        "507c_merge_loopdiff_v5",
        f"{PY_TRAIN} {BASE}/repo/scripts/prepare_v5_matched_data.py --mode merge_loopdiff --base-dir {BASE}",
        depends_on=[j_c0, j_c1],
    )

    # 3a. Pure Offline Head-to-Head (`0%` on-policy confound!)
    ck_ld_off = f"{BASE}/runs_v2/loopdiff_off_14b"
    ck_r1_off = f"{BASE}/runs_v2/sgp_delta1_off_14b"
    j_tr_ld_off = add(
        "508a_train_loopdiff_off_14b",
        f"{PY_TRAIN} -m loopstride.train_v3_dpo --model {OURO_14B} --data {BASE}/data/v5_loopdiff_off_dpo.jsonl "
        f"--output-dir {ck_ld_off} --epochs 1 --lr 4e-6 --grad-accum 16 --max-seq-len 3584 --no-trunc-rejected "
        f"--beta 2.0 --alpha-sft 1.0 --alpha-dpo 0.45 --lambda-prog 0.25 --lambda-anchor 0.15 --extrap-t5-prob 0.20 --seed 42",
        depends_on=[j_cm],
    )
    j_tr_r1_off = add(
        "508b_train_sgp_delta1_off_14b",
        f"{PY_TRAIN} -m loopstride.train_v3_dpo --model {OURO_14B} --data {BASE}/data/v5_sgp_delta1_off_dpo.jsonl "
        f"--output-dir {ck_r1_off} --epochs 1 --lr 4e-6 --grad-accum 16 --max-seq-len 3584 --no-trunc-rejected "
        f"--beta 2.0 --alpha-sft 1.0 --alpha-dpo 0.45 --lambda-prog 0.0 --lambda-anchor 0.0 --extrap-t5-prob 0.0 --seed 42",
        depends_on=[j_cm],
    )
    j_ev_ld_off4 = add_eval("508c_eval_loopdiff_off_14b_T4", ck_ld_off, "loopdiff_off_14b_T4", 4, [j_tr_ld_off], "math500,gsm8k")
    j_ev_r1_off4 = add_eval("508d_eval_sgp_delta1_off_14b_T4", ck_r1_off, "sgp_delta1_off_14b_T4", 4, [j_tr_r1_off], "math500,gsm8k")
    j_ev_ld_off6 = add_eval("508e_eval_loopdiff_off_14b_T6", ck_ld_off, "loopdiff_off_14b_T6", 6, [j_tr_ld_off], "math500")
    j_ev_r1_off6 = add_eval("508f_eval_sgp_delta1_off_14b_T6", ck_r1_off, "sgp_delta1_off_14b_T6", 6, [j_tr_r1_off], "math500")

    # 3b. Shared Un-Truncated On-Policy Head-to-Head (`100%` shared data!)
    ck_ld_dir = f"{BASE}/runs_v2/loopdiff_direct_14b"
    ck_r1_dir = f"{BASE}/runs_v2/sgp_delta1_direct_14b"
    j_tr_ld_dir = add(
        "509a_train_loopdiff_direct_14b",
        f"{PY_TRAIN} -m loopstride.train_v3_dpo --model {OURO_14B} --data {BASE}/data/v5_loopdiff_direct_dpo.jsonl "
        f"--output-dir {ck_ld_dir} --epochs 1 --lr 4e-6 --grad-accum 16 --max-seq-len 3584 --no-trunc-rejected "
        f"--beta 2.0 --alpha-sft 1.0 --alpha-dpo 0.45 --lambda-prog 0.25 --lambda-anchor 0.15 --extrap-t5-prob 0.20 --seed 42",
        depends_on=[j_cm],
    )
    j_tr_r1_dir = add(
        "509b_train_sgp_delta1_direct_14b",
        f"{PY_TRAIN} -m loopstride.train_v3_dpo --model {OURO_14B} --data {BASE}/data/v5_sgp_delta1_direct_dpo.jsonl "
        f"--output-dir {ck_r1_dir} --epochs 1 --lr 4e-6 --grad-accum 16 --max-seq-len 3584 --no-trunc-rejected "
        f"--beta 2.0 --alpha-sft 1.0 --alpha-dpo 0.45 --lambda-prog 0.0 --lambda-anchor 0.0 --extrap-t5-prob 0.0 --seed 42",
        depends_on=[j_cm],
    )
    j_ev_ld_dir4 = add_eval("509c_eval_loopdiff_direct_14b_T4", ck_ld_dir, "loopdiff_direct_14b_T4", 4, [j_tr_ld_dir], "math500,gsm8k")
    j_ev_r1_dir4 = add_eval("509d_eval_sgp_delta1_direct_14b_T4", ck_r1_dir, "sgp_delta1_direct_14b_T4", 4, [j_tr_r1_dir], "math500,gsm8k")
    j_ev_ld_dir6 = add_eval("509e_eval_loopdiff_direct_14b_T6", ck_ld_dir, "loopdiff_direct_14b_T6", 6, [j_tr_ld_dir], "math500")
    j_ev_r1_dir6 = add_eval("509f_eval_sgp_delta1_direct_14b_T6", ck_r1_dir, "sgp_delta1_direct_14b_T6", 6, [j_tr_r1_dir], "math500")

    # 4. Grand Finale Regrade (`B=10,000` Phipson-Smyth + Exact McNemar) & Updated Span Probe
    all_eval_deps = [
        j_vllm_chk, j_rg_init, j_s0_ana,
        j_qw_cf_ev, j_qw_ls_ev,
        j_26_cf_m, j_26_ls_m, j_26_cf_a, j_26_ls_a,
        j_ev_ld_off4, j_ev_r1_off4, j_ev_ld_off6, j_ev_r1_off6,
        j_ev_ld_dir4, j_ev_r1_dir4, j_ev_ld_dir6, j_ev_r1_dir6,
    ]
    add(
        "510_v5_grand_finale_ci_and_probe",
        f"{PY_TRAIN} {BASE}/repo/scripts/regrade_all.py --base-dir {BASE} && "
        f"{PY_TRAIN} -m loopstride.post_probe --base-dir {BASE} --max-traces 120",
        depends_on=all_eval_deps,
    )

    for name, j in jobs:
        (qdir / "pending" / f"{name}.json").write_text(json.dumps(j, indent=2), encoding="utf-8")

    print(f"[launch_v5_surgical] wrote {len(jobs)} jobs to {qdir}/pending!", flush=True)


if __name__ == "__main__":
    main()
