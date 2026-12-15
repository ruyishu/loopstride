#!/usr/bin/env python3
"""Physical Backbone Layer-Execution Counter inside `ouro_vllm` AND HuggingFace for T in {1, 2, 3, 4, 6}.

Fixes both v5 failure modes:
1. Runs each `ut_steps` in an isolated subprocess with `gpu_memory_utilization=0.35` so vLLM EngineCore / NCCL
   memory is 100% freed between `T` runs and fits comfortably on a single L20.
2. Attaches PyTorch `register_forward_pre_hook` directly onto the live `OuroForCausalLM`, `OuroDecoderLayer`,
   and per-loop `Attention` instances *after* vLLM warmup via `collective_rpc` (with in-process fallback),
   bypassing `@support_torch_compile` class-method wrapping and counting ONLY actual generation steps.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from loopstride.ouro_utils import load_model_and_tokenizer, make_ut_steps_variant_dir
from loopstride.vllm_hook_probe import attach_ouro_hooks, read_and_remove_ouro_hooks


def verify_single_ut(model_dir: str, ut_steps: int, tmp_root: Path) -> dict:
    import torch
    from vllm import LLM, SamplingParams

    vdir = make_ut_steps_variant_dir(model_dir, ut_steps, tmp_root / f"verify_T{ut_steps}")
    cfg = json.loads((vdir / "config.json").read_text(encoding="utf-8"))
    n_layers = int(cfg["num_hidden_layers"])

    llm = LLM(
        model=str(vdir),
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=512,
        gpu_memory_utilization=0.35,
        enforce_eager=True,
        max_num_seqs=2,
    )

    used_rpc = False
    try:
        rpc_res = llm.collective_rpc(attach_ouro_hooks)
        used_rpc = bool(rpc_res)
    except Exception:
        attach_ouro_hooks(None)

    sp = SamplingParams(n=1, temperature=0.0, max_tokens=8, ignore_eos=True)
    llm.generate(["Solve 2 + 3 ="], sp)

    if used_rpc:
        raw_stats = llm.collective_rpc(read_and_remove_ouro_hooks)[0]
    else:
        raw_stats = read_and_remove_ouro_hooks(None)

    fwd_steps = int(raw_stats["forward_steps"])
    total_layer_calls = int(raw_stats["decoder_layer_calls"])
    loops_per_step = round(total_layer_calls / max(1, fwd_steps * n_layers), 4)

    del llm
    import gc
    gc.collect()
    torch.cuda.empty_cache()

    # Also cross-check HuggingFace forward_all_loops physical layer invocations
    hf_model, hf_tok = load_model_and_tokenizer(model_dir, device="cuda", dtype=torch.bfloat16, total_ut_steps=ut_steps)
    hf_model.eval()
    hf_layer_calls = 0
    hf_handles = []
    for lyr in hf_model.model.layers:
        def _hf_pre(_m, _in):
            nonlocal hf_layer_calls
            hf_layer_calls += 1
        hf_handles.append(lyr.register_forward_pre_hook(_hf_pre))
    with torch.no_grad():
        inp = hf_tok("Solve 2 + 3 =", return_tensors="pt").to("cuda")
        _, h_list, _ = hf_model.model(input_ids=inp["input_ids"], use_cache=False)
    for h in hf_handles:
        h.remove()
    hf_loops = round(hf_layer_calls / max(1, n_layers), 4)

    return {
        "configured_ut_steps": ut_steps,
        "num_hidden_layers": n_layers,
        "forward_steps_observed": fwd_steps,
        "total_decoder_layer_calls": total_layer_calls,
        "ut_step_attention_calls": raw_stats.get("ut_step_calls", {}),
        "measured_physical_loops_per_step": loops_per_step,
        "hf_hidden_states_len": len(h_list),
        "hf_measured_physical_loops": hf_loops,
        "exact_match": (
            fwd_steps >= 8
            and abs(loops_per_step - float(ut_steps)) < 1e-3
            and abs(hf_loops - float(ut_steps)) < 1e-3
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", default="/data/ibu-bi-ai-share-disk/zk/project/loopstride")
    ap.add_argument("--model", default="/data/ibu-bi-ai-share-disk/zk/project/ourloop/models/hf/Ouro-1.4B-Thinking")
    ap.add_argument("--single-ut", type=int, default=0)
    ap.add_argument("--single-out", default="")
    args = ap.parse_args()

    base = Path(args.base_dir)
    tmp_root = base / "evals_v2" / "_ut_verify_tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)

    if args.single_ut > 0:
        res = verify_single_ut(args.model, args.single_ut, tmp_root)
        if args.single_out:
            Path(args.single_out).write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(json.dumps(res), flush=True)
        assert res["exact_match"], f"Single UT={args.single_ut} physical verification failed: {res}"
        return

    out = []
    for t in (1, 2, 3, 4, 6):
        part_json = tmp_root / f"res_T{t}.json"
        if part_json.exists():
            part_json.unlink()
        env = os.environ.copy()
        env["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        cp = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--base-dir",
                str(base),
                "--model",
                args.model,
                "--single-ut",
                str(t),
                "--single-out",
                str(part_json),
            ],
            env=env,
            check=True,
        )
        assert cp.returncode == 0 and part_json.exists()
        out.append(json.loads(part_json.read_text(encoding="utf-8")))

    rep = base / "reports" / "VLLM_T6_PHYSICAL_VERIFICATION.json"
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[verify_vllm_loops] ALL EXACT MATCHES PASSED:", json.dumps(out, indent=2), flush=True)
    assert all(r["exact_match"] for r in out), f"Physical loop verification failed: {out}"


if __name__ == "__main__":
    main()
