"""Worker-safe PyTorch forward-pre-hook counter for Ouro physical loop verification inside vLLM."""
from __future__ import annotations

import gc
from typing import Any

_STATE: dict[str, Any] = {
    "forward_steps": 0,
    "decoder_layer_calls": 0,
    "ut_step_calls": {},
    "handles": [],
    "num_hidden_layers": 0,
    "configured_ut_steps": 0,
}


def _find_ouro_causal_lm(worker_or_none: Any = None) -> Any:
    if worker_or_none is not None:
        mr = getattr(worker_or_none, "model_runner", None)
        if mr is not None and getattr(mr, "model", None) is not None:
            return mr.model
        w = getattr(worker_or_none, "worker", None)
        if w is not None:
            mr2 = getattr(w, "model_runner", None)
            if mr2 is not None and getattr(mr2, "model", None) is not None:
                return mr2.model
    for obj in gc.get_objects():
        try:
            if type(obj).__name__ == "OuroForCausalLM" and hasattr(obj, "model"):
                return obj
        except Exception:
            continue
    raise RuntimeError("Could not locate live OuroForCausalLM instance in process!")


def attach_ouro_hooks(worker_or_none: Any = None) -> dict[str, Any]:
    for h in _STATE["handles"]:
        try:
            h.remove()
        except Exception:
            pass
    _STATE["handles"] = []
    _STATE["forward_steps"] = 0
    _STATE["decoder_layer_calls"] = 0
    _STATE["ut_step_calls"] = {}

    causal_lm = _find_ouro_causal_lm(worker_or_none)
    ouro_model = causal_lm.model
    layers = list(ouro_model.layers)
    _STATE["num_hidden_layers"] = len(layers)
    _STATE["configured_ut_steps"] = int(getattr(ouro_model, "total_ut_steps", 0))

    def _on_model_pre(_mod: Any, _inp: Any) -> None:
        _STATE["forward_steps"] += 1

    def _on_layer_pre(_mod: Any, _inp: Any) -> None:
        _STATE["decoder_layer_calls"] += 1

    _STATE["handles"].append(causal_lm.register_forward_pre_hook(_on_model_pre))
    for lyr in layers:
        _STATE["handles"].append(lyr.register_forward_pre_hook(_on_layer_pre))
        if hasattr(lyr, "self_attn") and hasattr(lyr.self_attn, "attn"):
            for ut_i, attn_mod in enumerate(lyr.self_attn.attn):
                def _make_ut_hook(idx: int):
                    def _on_ut(_m: Any, _in: Any) -> None:
                        _STATE["ut_step_calls"][str(idx)] = _STATE["ut_step_calls"].get(str(idx), 0) + 1
                    return _on_ut
                _STATE["handles"].append(attn_mod.register_forward_pre_hook(_make_ut_hook(ut_i)))

    return {
        "attached": True,
        "num_hidden_layers": _STATE["num_hidden_layers"],
        "configured_ut_steps": _STATE["configured_ut_steps"],
    }


def read_and_remove_ouro_hooks(worker_or_none: Any = None) -> dict[str, Any]:
    for h in _STATE["handles"]:
        try:
            h.remove()
        except Exception:
            pass
    _STATE["handles"] = []
    return {
        "forward_steps": int(_STATE["forward_steps"]),
        "decoder_layer_calls": int(_STATE["decoder_layer_calls"]),
        "ut_step_calls": dict(_STATE["ut_step_calls"]),
        "num_hidden_layers": int(_STATE["num_hidden_layers"]),
        "configured_ut_steps": int(_STATE["configured_ut_steps"]),
    }
