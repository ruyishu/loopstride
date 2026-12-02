"""Module 4: Fixed-Loop Online Stride-GRPO Trainer.

Refines a LoopStride SFT checkpoint on verifiable math problems using fixed T=4 loops:
- Reward = 1[correct] * (1.0 + brevity_coef * clip(1 - len / L_ref, 0, 1))
- Preserves cross-loop fixed-point stability with lightweight anchor regularization.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .data_prep import INSTR_MATH
from .grading import read_jsonl, verify_math_answer
from .ouro_utils import (
    chunked_kl_anchor,
    chunked_token_nll,
    forward_all_loops,
    get_lm_head,
    is_ouro_model,
    load_model_and_tokenizer,
    save_pretrained_with_remote_code,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--max-new-tokens", type=int, default=1280)
    ap.add_argument("--ref-len", type=float, default=1024.0)
    ap.add_argument("--brevity-coef", type=float, default=0.25)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--lr", type=float, default=3e-6)
    ap.add_argument("--kl-beta", type=float, default=0.03)
    ap.add_argument("--lambda-anchor", type=float, default=0.08)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")

    rows = read_jsonl(args.prompts)
    # Prioritize GSM8K + MATH medium-difficulty prompts so T=4 rollouts have high variance within max_new_tokens
    preferred = [r for r in rows if str(r.get("source", "")).lower() in ("gsm8k", "math", "math_train", "hendrycks_math")]
    others = [r for r in rows if r not in preferred]
    rng = random.Random(args.seed)
    rng.shuffle(preferred)
    rng.shuffle(others)
    rows = preferred + others

    policy, tok = load_model_and_tokenizer(args.model, device=device, total_ut_steps=4, gradient_checkpointing=False)
    ref_model, _ = load_model_and_tokenizer(args.model, device=device, total_ut_steps=4, gradient_checkpointing=False)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    ouro_flag = is_ouro_model(policy)
    if ouro_flag and hasattr(policy, "model") and hasattr(policy.model, "early_exit_gate"):
        for p in policy.model.early_exit_gate.parameters():
            p.requires_grad = False

    trainable = [p for p in policy.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    lm_head = get_lm_head(policy)
    ref_head = get_lm_head(ref_model)

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_id = tok.eos_token_id

    t0 = time.time()
    logs: list[dict[str, Any]] = []
    updates = 0

    for idx in range(min(args.steps, len(rows))):
        item = rows[idx]
        q = str(item["question"]).strip()
        gold = str(item["answer"]).strip()
        msgs = [{"role": "user", "content": q + "\n\n" + INSTR_MATH}]
        prompt_str = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

        p_ids = tok(prompt_str, add_special_tokens=False)["input_ids"]
        if len(p_ids) > 1024:
            continue

        # 1. Batched Fixed-Loop Rollout (G trajectories in parallel)
        policy.eval()
        policy.config.use_cache = True
        inp_batch = torch.tensor([p_ids] * args.group_size, dtype=torch.long, device=device)
        attn_batch = torch.ones_like(inp_batch)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen_out = policy.generate(
                input_ids=inp_batch,
                attention_mask=attn_batch,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=0.9,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )

        p_len = len(p_ids)
        rewards: list[float] = []
        comp_seqs: list[list[int]] = []
        correct_flags: list[bool] = []
        lengths: list[int] = []

        for g in range(args.group_size):
            out_ids = gen_out[g, p_len:].tolist()
            # Trim after first eos_id
            if eos_id in out_ids:
                cut = out_ids.index(eos_id) + 1
                out_ids = out_ids[:cut]
            text = tok.decode(out_ids, skip_special_tokens=False)
            ok = verify_math_answer(text, gold) and (("</think>" in text) if ouro_flag else True)
            brevity = max(0.0, min(1.0, 1.0 - len(out_ids) / args.ref_len))
            r_val = (1.0 + args.brevity_coef * brevity) if ok else 0.0
            rewards.append(r_val)
            comp_seqs.append(p_ids + out_ids)
            correct_flags.append(ok)
            lengths.append(len(out_ids))

        r_tensor = torch.tensor(rewards, dtype=torch.float32, device=device)
        std_r = float(r_tensor.std().item())
        if std_r < 1e-4:
            continue
        adv = (r_tensor - r_tensor.mean()) / (std_r + 1e-5)

        # 2. Policy Gradient + Reference KL + Loop Anchor Step
        policy.train()
        policy.gradient_checkpointing_enable()
        policy.config.use_cache = False
        opt.zero_grad(set_to_none=True)

        step_loss_val = 0.0
        for g in range(args.group_size):
            seq = comp_seqs[g]
            if len(seq) <= p_len + 2:
                continue
            inp = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
            tgt = torch.tensor(seq[p_len:], dtype=torch.long, device=device)
            ans_slice = slice(p_len - 1, len(seq) - 1)

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_ref, _ = forward_all_loops(ref_model, inp, use_cache=False)
                ref_nll = chunked_token_nll(ref_head, h_ref[-1][0, ans_slice], tgt, chunk_size=512)
                # Since policy has not stepped yet for this rollout batch, detached pol_nll == old_nll;
                # compute old_nll under eval mode without dropout/grad so ratio starts at 1.0 cleanly.
                policy.eval()
                h_old, _ = forward_all_loops(policy, inp, use_cache=False)
                old_nll = chunked_token_nll(lm_head, h_old[-1][0, ans_slice], tgt, chunk_size=512).detach()
                policy.train()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_pol, _ = forward_all_loops(policy, inp, use_cache=False)
                pol_nll = chunked_token_nll(lm_head, h_pol[-1][0, ans_slice], tgt, chunk_size=512)
                # Clipped GRPO surrogate objective (prevents negative-advantage explosion)
                ratio = torch.exp(torch.clamp(old_nll - pol_nll, min=-3.0, max=3.0))
                surr1 = ratio * adv[g]
                surr2 = torch.clamp(ratio, 0.8, 1.2) * adv[g]
                pg_surr = -torch.min(surr1, surr2).mean()

                log_ref_over_pol = torch.clamp(pol_nll - ref_nll.detach(), min=-5.0, max=5.0)
                kl_est = (torch.exp(log_ref_over_pol) - log_ref_over_pol - 1.0).mean()

                pg_loss = pg_surr + args.kl_beta * kl_est
                anc_loss = pg_loss.new_zeros(())
                if ouro_flag and len(h_pol) >= 4 and args.lambda_anchor > 0.0:
                    # Anchor low-NLL tokens so RL preserves fixed-point stability
                    low_mask = pol_nll.detach() < 0.20
                    if low_mask.any():
                        anc_loss = chunked_kl_anchor(
                            lm_head, h_pol[1][0, ans_slice][low_mask], h_pol[3][0, ans_slice][low_mask], chunk_size=256
                        )
                loss_g = (pg_loss + args.lambda_anchor * anc_loss) / float(args.group_size)

            loss_g.backward()
            step_loss_val += float(loss_g.detach().item())

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        updates += 1

        if updates % 10 == 0 or updates == 1:
            rec = {
                "prompt_idx": idx + 1,
                "updates": updates,
                "acc_batch": round(sum(correct_flags) / len(correct_flags), 3),
                "mean_len": round(sum(lengths) / len(lengths), 1),
                "mean_reward": round(float(r_tensor.mean().item()), 3),
                "loss": round(step_loss_val, 4),
                "elapsed_min": round((time.time() - t0) / 60.0, 2),
            }
            logs.append(rec)
            print(f"[grpo] {json.dumps(rec)}", flush=True)

    out_p = Path(args.output_dir)
    save_pretrained_with_remote_code(policy, tok, args.model, out_p)
    (out_p / "grpo_summary.json").write_text(
        json.dumps({"updates": updates, "wall_minutes": round((time.time() - t0) / 60.0, 2), "logs": logs[-15:]}, indent=2),
        encoding="utf-8",
    )
    print(f"[grpo] saved RL checkpoint -> {out_p} (updates={updates})")


if __name__ == "__main__":
    main()
