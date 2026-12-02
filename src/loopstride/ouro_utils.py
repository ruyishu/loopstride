"""Utilities for Ouro Looped Language Models and Dense baselines:
- Safe multi-loop hidden state forward pass
- Memory-efficient chunked token NLL and KL divergence (prevents [B, S, 4, V] OOM)
- Safe UniversalTransformerCache cloning for incremental stride probing
- Checkpoint saving with remote-code files for seamless vLLM & HF loading
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def is_ouro_model(model_or_config: Any) -> bool:
    cfg = getattr(model_or_config, "config", model_or_config)
    model_type = getattr(cfg, "model_type", "") or ""
    arch = "".join(getattr(cfg, "architectures", []) or [])
    return "ouro" in model_type.lower() or "ouro" in arch.lower() or hasattr(cfg, "total_ut_steps")


def set_ouro_ut_steps(model: torch.nn.Module, steps: int) -> None:
    """Set recurrent loop count on BOTH config and OuroModel instance attribute (`self.total_ut_steps`)."""
    raw_m = model.module if hasattr(model, "module") else model
    if hasattr(raw_m, "config") and hasattr(raw_m.config, "total_ut_steps"):
        raw_m.config.total_ut_steps = int(steps)
    if hasattr(raw_m, "model") and hasattr(raw_m.model, "total_ut_steps"):
        raw_m.model.total_ut_steps = int(steps)


def format_chat_prompt_clean(tok: Any, user_content: str) -> str:
    """Format user prompt cleanly for both Ouro and Qwen3 without injecting empty `<think>\\n\\n</think>` blocks.
    Strips any trailing `<think>` added by Qwen3's template when training concatenates `<think>...`,
    or returns exact generation prompt for inference.
    """
    msgs = [{"role": "user", "content": user_content}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        return f"User: {user_content}\n\nAssistant:\n"


def align_prompt_and_think_target(prompt_str: str, ans_with_eos: str) -> tuple[str, str]:
    """Ensure exactly ONE `<think>` boundary between prompt_str and assistant target (fixes Qwen3 double-<think>)."""
    r_prompt = prompt_str.rstrip()
    if r_prompt.endswith("<think>") and ans_with_eos.lstrip().startswith("<think>"):
        cut = prompt_str.rfind("<think>")
        return prompt_str[:cut], ans_with_eos.lstrip()
    return prompt_str, ans_with_eos


def load_model_and_tokenizer(
    model_path: str | Path,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    total_ut_steps: int | None = None,
    gradient_checkpointing: bool = False,
):
    model_path = str(model_path)
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    if total_ut_steps is not None and hasattr(cfg, "total_ut_steps"):
        cfg.total_ut_steps = int(total_ut_steps)
    if hasattr(cfg, "early_exit_threshold"):
        cfg.early_exit_threshold = 1.0  # Fixed full-loop execution (no dynamic early exit)

    if gradient_checkpointing:
        cfg.use_cache = False

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        config=cfg,
        trust_remote_code=True,
        torch_dtype=dtype,
    ).to(device)

    if total_ut_steps is not None and hasattr(model, "model") and hasattr(model.model, "total_ut_steps"):
        model.model.total_ut_steps = int(total_ut_steps)

    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    return model, tok


def forward_all_loops(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    past_key_values: Any = None,
    use_cache: bool = False,
) -> tuple[list[torch.Tensor], Any]:
    """Return list of normalized hidden states per loop [h_1, ..., h_T] (or [h_final] for Dense)."""
    raw_model = model.module if hasattr(model, "module") else model
    if is_ouro_model(raw_model):
        outputs, hidden_states_list, _ = raw_model.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        return hidden_states_list, outputs.past_key_values
    else:
        outputs = raw_model.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        return [outputs.last_hidden_state], outputs.past_key_values


def get_lm_head(model: torch.nn.Module) -> torch.nn.Module:
    raw_model = model.module if hasattr(model, "module") else model
    return raw_model.lm_head


def chunked_token_nll(
    lm_head: torch.nn.Module,
    hidden_flat: torch.Tensor,
    targets_flat: torch.Tensor,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Compute per-token cross-entropy NLL on flattened [N, D] hidden states without materializing [N, V] at once."""
    n = hidden_flat.shape[0]
    if n == 0:
        return hidden_flat.new_zeros((0,), dtype=torch.float32)
    out_nlls: list[torch.Tensor] = []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        logits = lm_head(hidden_flat[start:end]).float()
        nll = F.cross_entropy(logits, targets_flat[start:end], reduction="none")
        out_nlls.append(nll)
    return torch.cat(out_nlls, dim=0)


def chunked_token_nll_and_top1(
    lm_head: torch.nn.Module,
    hidden_flat: torch.Tensor,
    targets_flat: torch.Tensor,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (nll [N], top1_ids [N]) with minimal peak VRAM."""
    n = hidden_flat.shape[0]
    if n == 0:
        return hidden_flat.new_zeros((0,), dtype=torch.float32), targets_flat.new_zeros((0,))
    nlls: list[torch.Tensor] = []
    top1s: list[torch.Tensor] = []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        logits = lm_head(hidden_flat[start:end]).float()
        nlls.append(F.cross_entropy(logits, targets_flat[start:end], reduction="none"))
        top1s.append(logits.argmax(dim=-1))
    return torch.cat(nlls, dim=0), torch.cat(top1s, dim=0)


def chunked_kl_anchor(
    lm_head: torch.nn.Module,
    h_teacher_detached: torch.Tensor,
    h_student: torch.Tensor,
    temperature: float = 1.0,
    chunk_size: int = 384,
) -> torch.Tensor:
    """Compute mean KL(stop_grad(p_teacher) || p_student) across [N, D] tokens in memory-bounded chunks."""
    n = h_student.shape[0]
    if n == 0:
        return h_student.sum() * 0.0
    total_kl = h_student.new_zeros((), dtype=torch.float32)
    h_ref = h_teacher_detached.detach()
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        with torch.no_grad():
            p_ref = F.softmax(lm_head(h_ref[start:end]).float() / temperature, dim=-1)
        log_p_stu = F.log_softmax(lm_head(h_student[start:end]).float() / temperature, dim=-1)
        kl_sum = F.kl_div(log_p_stu, p_ref, reduction="sum") * (temperature ** 2)
        total_kl = total_kl + kl_sum
    return total_kl / float(n)


def clone_past_key_values(past_kv: Any) -> Any:
    """Shallow-clone KV cache container and tensor references so candidate continuations don't mutate prefix cache."""
    if past_kv is None:
        return None
    cls = type(past_kv)
    # UniversalTransformerCache in Ouro
    if hasattr(past_kv, "key_cache") and hasattr(past_kv, "value_cache") and hasattr(past_kv, "max_cache_size"):
        new_cache = cls(past_kv.max_cache_size)
        # Clone list & slice/reference tensors safely (update() does torch.cat returning a new tensor!)
        new_cache.key_cache = [t.clone() if t is not None else None for t in past_kv.key_cache]
        new_cache.value_cache = [t.clone() if t is not None else None for t in past_kv.value_cache]
        if hasattr(past_kv, "_seen_tokens"):
            new_cache._seen_tokens = past_kv._seen_tokens
        if hasattr(past_kv, "layers") and past_kv.layers:
            import copy
            new_cache.layers = copy.deepcopy(past_kv.layers)
        return new_cache
    import copy
    return copy.deepcopy(past_kv)


def save_pretrained_with_remote_code(
    model: torch.nn.Module,
    tokenizer: Any,
    source_model_dir: str | Path,
    output_dir: str | Path,
) -> None:
    """Save HF checkpoint and copy custom modeling/configuration files so vLLM and AutoModel load directly."""
    out_p = Path(output_dir)
    src_p = Path(source_model_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    raw_model = model.module if hasattr(model, "module") else model
    # Ensure use_cache=True and early_exit_threshold=1.0 in saved config
    raw_model.config.use_cache = True
    if hasattr(raw_model.config, "early_exit_threshold"):
        raw_model.config.early_exit_threshold = 1.0
    raw_model.save_pretrained(out_p, safe_serialization=True)
    tokenizer.save_pretrained(out_p)
    for py_file in src_p.glob("*.py"):
        shutil.copy2(py_file, out_p / py_file.name)


def make_ut_steps_variant_dir(base_ckpt_dir: str | Path, ut_steps: int, variant_dir: str | Path) -> Path:
    """Create a zero-disk-overhead symlinked checkpoint directory overriding total_ut_steps=T for vLLM/HF eval."""
    src = Path(base_ckpt_dir).resolve()
    dst = Path(variant_dir)
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if item.name == "config.json":
            import os
            cfg = json.loads(item.read_text(encoding="utf-8"))
            cfg["total_ut_steps"] = int(ut_steps)
            cfg["early_exit_threshold"] = 1.0
            tmp_cfg = dst / f"config.json.tmp.{os.getpid()}"
            tmp_cfg.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
            tmp_cfg.replace(target)
        else:
            if target.is_symlink():
                try:
                    if target.resolve() == item.resolve():
                        continue
                except Exception:
                    pass
                target.unlink()
            elif target.exists():
                target.unlink()
            target.symlink_to(item)
    return dst
