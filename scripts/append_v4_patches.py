#!/usr/bin/env python3
"""Append the two surgical fair-comparison patches into queue_v2/pending:
1. `306d_train_loopstride_direct_14b`: Starts directly from fresh `OURO_14B` (exact same starting checkpoint & 152 steps as `303`)
   with `v3_onpolicy_dpo.jsonl` (`r=4` depth-aware pruning + `T=4` on-policy shortest-correct pairs) + `L_prog + L_anchor + T=5`!
2. `306i_build_pure_sgpcot_dpo` -> `306j_train_pure_sgpcot_r1_14b`: Uncontaminated Pure `SGP-CoT (r=1)` baseline (2,462 pairs, 59.8% ratio,
   ZERO `LoopStride` `T=4` on-policy trajectories leaked in!) + vanilla DPO!
3. Updates `313_grand_finale_span_probe_and_ci` dependencies and sets `DEADLINE.json` to `2026-12-02 11:10 / 11:45` (clean release before 12:00).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

BASE = "/data/ibu-bi-ai-share-disk/zk/project/loopstride"
PY_TRAIN = "/data/ibu-bi-ai-share-disk/zk/envs/nanoopd/bin/python"
PY_VLLM = "/data/ibu-bi-ai-share-disk/zk/envs/ouro_vllm/bin/python"
OURO_14B = "/data/ibu-bi-ai-share-disk/zk/project/ourloop/models/hf/Ouro-1.4B-Thinking"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue-dir", default=f"{BASE}/queue_v2")
    args = ap.parse_args()

    qdir = Path(args.queue_dir)
    pdir = qdir / "pending"
    ddir = qdir / "done"

    (qdir / "DEADLINE.json").write_text(
        json.dumps(
            {
                "no_new_after": "2026-12-02T11:10:00+08:00",
                "hard_stop_at": "2026-12-02T11:45:00+08:00",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    jobs: list[tuple[str, dict]] = []

    def add(name: str, cmd: str, depends_on: list[str] | None = None) -> str:
        if (ddir / f"{name}.json").exists():
            return name
        jobs.append((name, {"name": name, "cmd": cmd, "depends_on": depends_on or []}))
        return name

    def add_eval(job_name: str, model_path: str, eval_tag: str, ut_steps: int, deps: list[str], benches: str, aime_n: int = 8) -> str:
        return add(
            job_name,
            f"{PY_VLLM} -m loopstride.eval_runner --backend vllm "
            f"--model {model_path} --name {eval_tag} --ut-steps {ut_steps} "
            f"--benches {benches} --limit 0 --gsm-limit 500 "
            f"--aime-samples {aime_n} --temperature 0.6 --max-new-tokens 6144 "
            f"--out-dir {BASE}/evals_v2 --gpu-mem 0.88",
            depends_on=deps,
        )

    # Patch A: LoopStride-Direct-1.4B (Single-stage directly from fresh OURO_14B!)
    ck_dir = f"{BASE}/runs_v2/loopstride_direct_14b"
    j_dir_tr = add(
        "306d_train_loopstride_direct_14b",
        f"{PY_TRAIN} -m loopstride.train_v3_dpo "
        f"--model {OURO_14B} --data {BASE}/data/v3_onpolicy_dpo.jsonl --output-dir {ck_dir} "
        f"--epochs 1 --lr 4e-6 --grad-accum 16 --max-seq-len 2688 "
        f"--beta 2.0 --alpha-sft 1.0 --alpha-dpo 0.45 --lambda-prog 0.25 --lambda-anchor 0.15 --extrap-t5-prob 0.20 --seed 42",
    )
    j_dir_m = add_eval("306e_eval_loopstride_direct_14b_T4_math_gsm", ck_dir, "loopstride_direct_14b_T4", 4, [j_dir_tr], "math500,gsm8k")
    j_dir_a = add_eval("306f_eval_loopstride_direct_14b_T4_aime", ck_dir, "loopstride_direct_14b_T4", 4, [j_dir_tr], "aime24,aime25", aime_n=8)
    j_dir_6 = add_eval("306g_eval_loopstride_direct_14b_T6_math", ck_dir, "loopstride_direct_14b_T6", 6, [j_dir_tr], "math500")
    j_dir_gpqa = add_eval("306h_eval_gpqa_direct_14b_T4", ck_dir, "gpqa_direct_14b_T4", 4, [j_dir_tr], "gpqa_diamond")

    # Patch B: Uncontaminated Pure-SGP-CoT (r=1) (2,462 pure r=1 pruned pairs, ZERO T=4 rollout leakage!)
    j_psgp_d = add(
        "306i_build_pure_sgpcot_dpo",
        f"{PY_TRAIN} -m loopstride.onpolicy_v3 --mode build_pure_sgpcot_dpo --base-dir {BASE} --output {BASE}/data/v3_pure_sgpcot_r1_dpo.jsonl",
    )
    ck_psgp = f"{BASE}/runs_v2/pure_sgpcot_r1_14b"
    j_psgp_tr = add(
        "306j_train_pure_sgpcot_r1_14b",
        f"{PY_TRAIN} -m loopstride.train_v3_dpo "
        f"--model {OURO_14B} --data {BASE}/data/v3_pure_sgpcot_r1_dpo.jsonl --output-dir {ck_psgp} "
        f"--epochs 1 --lr 4e-6 --grad-accum 16 --max-seq-len 2688 "
        f"--beta 2.0 --alpha-sft 1.0 --alpha-dpo 0.45 --lambda-prog 0.0 --lambda-anchor 0.0 --extrap-t5-prob 0.0 --seed 42",
        depends_on=[j_psgp_d],
    )
    j_psgp_m = add_eval("306k_eval_pure_sgpcot_r1_14b_T4_math_gsm", ck_psgp, "pure_sgpcot_r1_14b_T4", 4, [j_psgp_tr], "math500,gsm8k")
    j_psgp_a = add_eval("306l_eval_pure_sgpcot_r1_14b_T4_aime", ck_psgp, "pure_sgpcot_r1_14b_T4", 4, [j_psgp_tr], "aime24,aime25", aime_n=8)
    j_psgp_6 = add_eval("306m_eval_pure_sgpcot_r1_14b_T6_math", ck_psgp, "pure_sgpcot_r1_14b_T6", 6, [j_psgp_tr], "math500")

    for name, job in jobs:
        (pdir / f"{name}.json").write_text(json.dumps(job, indent=2), encoding="utf-8")

    # Update 313_grand_finale_span_probe_and_ci to wait for these new jobs too!
    f313 = pdir / "313_grand_finale_span_probe_and_ci.json"
    if f313.exists():
        j313 = json.loads(f313.read_text(encoding="utf-8"))
        deps = list(dict.fromkeys(j313.get("depends_on", []) + [j_dir_m, j_dir_a, j_dir_6, j_dir_gpqa, j_psgp_m, j_psgp_a, j_psgp_6]))
        j313["depends_on"] = deps
        f313.write_text(json.dumps(j313, indent=2), encoding="utf-8")

    print(f"[append_v4_patches] appended {len(jobs)} fair-comparison jobs & updated 313 finale!")


if __name__ == "__main__":
    main()
