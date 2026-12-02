#!/usr/bin/env python3
"""Physical Backbone Layer-Execution Counter inside `ouro_vllm` for T=2, T=4, T=6.

Resolves audit item #5 with indisputable empirical proof:
Hooks `OuroDecoderLayer.forward` inside a live vLLM `LLM(..., enforce_eager=True)` engine for `T in (2, 4, 6)`
on a fixed 8-token decode (`ignore_eos=True, max_tokens=8`), counting exact physical layer invocations per generated token!
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from loopstride.ouro_utils import make_ut_steps_variant_dir


def verify_one_ut(model_dir: str, ut_steps: int, tmp_root: Path) -> dict:
    from vllm import LLM, SamplingParams
    import vllm.model_executor.models.ouro as vllm_ouro

    call_counter = {"layer0_calls": 0, "forward_steps": 0}
    orig_model_fwd = vllm_ouro.OuroModel.forward
    orig_layer_fwd = vllm_ouro.OuroDecoderLayer.forward

    def wrapped_model_fwd(self, *args, **kwargs):
        call_counter["forward_steps"] += 1
        return orig_model_fwd(self, *args, **kwargs)

    def wrapped_layer_fwd(self, *args, **kwargs):
        call_counter["layer0_calls"] += 1
        return orig_layer_fwd(self, *args, **kwargs)

    vllm_ouro.OuroModel.forward = wrapped_model_fwd
    vllm_ouro.OuroDecoderLayer.forward = wrapped_layer_fwd
    try:
        vdir = make_ut_steps_variant_dir(model_dir, ut_steps, tmp_root / f"verify_T{ut_steps}")
        cfg = json.loads((vdir / "config.json").read_text(encoding="utf-8"))
        n_layers = int(cfg["num_hidden_layers"])
        llm = LLM(
            model=str(vdir),
            trust_remote_code=True,
            dtype="bfloat16",
            max_model_len=512,
            gpu_memory_utilization=0.60,
            enforce_eager=True,
            max_num_seqs=2,
        )
        call_counter["layer0_calls"] = 0
        call_counter["forward_steps"] = 0
        sp = SamplingParams(n=1, temperature=0.0, max_tokens=8, ignore_eos=True)
        llm.generate(["Solve 2 + 3 ="], sp)
        total_layer_calls = call_counter["layer0_calls"]
        fwd_steps = call_counter["forward_steps"]
        loops_per_step = round(total_layer_calls / max(1, fwd_steps * n_layers), 4)
        del llm
        import gc, torch
        gc.collect()
        torch.cuda.empty_cache()
        return {
            "configured_ut_steps": ut_steps,
            "num_hidden_layers": n_layers,
            "forward_steps_observed": fwd_steps,
            "total_decoder_layer_calls": total_layer_calls,
            "measured_physical_loops_per_step": loops_per_step,
            "exact_match": abs(loops_per_step - float(ut_steps)) < 1e-3,
        }
    finally:
        vllm_ouro.OuroModel.forward = orig_model_fwd
        vllm_ouro.OuroDecoderLayer.forward = orig_layer_fwd


def main() -> None:
    base = Path("/data/ibu-bi-ai-share-disk/zk/project/loopstride")
    ouro14 = "/data/ibu-bi-ai-share-disk/zk/project/ourloop/models/hf/Ouro-1.4B-Thinking"
    tmp_root = base / "evals_v2" / "_ut_verify_tmp"
    out = [verify_one_ut(ouro14, t, tmp_root) for t in (2, 4, 6)]
    rep = base / "reports" / "VLLM_T6_PHYSICAL_VERIFICATION.json"
    rep.parent.mkdir(parents=True, exist_ok=True)
    rep.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("[verify_vllm_loops]", json.dumps(out, indent=2), flush=True)
    assert all(r["exact_match"] for r in out), f"Physical loop verification failed: {out}"


if __name__ == "__main__":
    main()
