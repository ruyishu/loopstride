"""LoopStride-v3 Memory-Safe Loop-Aligned RFT + Length-Normalized DPO Trainer.

Jointly optimizes:
  L = alpha_sft * L_sft(y+) + alpha_dpo * L_DPO_lennorm(y+, y-) + lambda_prog * L_prog(y+) + lambda_anchor * L_anchor(y+)
  with multi-loop CE on y+ and 20% T=5 contraction unroll to preserve high-loop (T=6) extrapolation stability.

Memory optimization for single 46GB L20 GPU:
1. Phase A: Precomputes length-normalized reference log-probs (ref_logp_pos, ref_logp_neg) once under no_grad,
   so no frozen reference model occupies GPU VRAM during training.
2. Phase B: Exact decoupled chain-rule backward for L_DPO(p+, p-) so only ONE sequence's activation graph
   lives in GPU memory at any instant (<16GB peak VRAM!).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .data_prep import INSTR_MATH
from .grading import read_jsonl
from .ouro_utils import (
    align_prompt_and_think_target,
    chunked_kl_anchor,
    chunked_token_nll,
    format_chat_prompt_clean,
    forward_all_loops,
    get_lm_head,
    is_ouro_model,
    load_model_and_tokenizer,
    save_pretrained_with_remote_code,
    set_ouro_ut_steps,
)
from .train_sft import spans_to_token_mask


def encode_pair(row: dict[str, Any], tok: Any, max_seq_len: int, no_trunc_rejected: bool = False) -> dict[str, Any] | None:
    eos_str = tok.eos_token or "<|im_end|>"
    q = str(row["question"]).strip()
    prompt_raw = format_chat_prompt_clean(tok, q + "\n\n" + INSTR_MATH)

    def _prep_resp(text: str) -> str:
        t = text.strip()
        return t if t.endswith(eos_str) else (t + eos_str)

    pos_str = _prep_resp(str(row["chosen"]))
    neg_str = _prep_resp(str(row["rejected"]))

    p_str, pos_str = align_prompt_and_think_target(prompt_raw, pos_str)
    _, neg_str = align_prompt_and_think_target(prompt_raw, neg_str)

    p_ids = tok(p_str, add_special_tokens=False)["input_ids"]
    if len(p_ids) > 896:
        return None

    try:
        enc_pos = tok(pos_str, add_special_tokens=False, return_offsets_mapping=True)
        pos_ids = enc_pos["input_ids"]
        offsets = enc_pos["offset_mapping"]
        prog_tok = spans_to_token_mask(offsets, row.get("prog_char_spans", []))
        anchor_tok = spans_to_token_mask(offsets, row.get("anchor_char_spans", []))
    except Exception:
        pos_ids = tok(pos_str, add_special_tokens=False)["input_ids"]
        prog_tok = [False] * len(pos_ids)
        anchor_tok = [True] * len(pos_ids)

    neg_ids = tok(neg_str, add_special_tokens=False)["input_ids"]
    if len(pos_ids) < 8 or len(neg_ids) < 8:
        return None

    if len(p_ids) + len(pos_ids) > max_seq_len:
        return None
    if no_trunc_rejected and (len(p_ids) + len(neg_ids) > max_seq_len):
        return None

    max_neg_ans = max_seq_len - len(p_ids)
    if max_neg_ans < 32:
        return None
    if len(neg_ids) > max_neg_ans:
        neg_ids = neg_ids[:max_neg_ans]

    return {
        "p_ids": p_ids,
        "pos_ids": pos_ids,
        "neg_ids": neg_ids,
        "prog_tok": prog_tok,
        "anchor_tok": anchor_tok,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=4e-6)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-seq-len", type=int, default=2688)
    ap.add_argument("--beta", type=float, default=2.0, help="DPO temperature on length-normalized log-probs")
    ap.add_argument("--alpha-sft", type=float, default=1.0)
    ap.add_argument("--alpha-dpo", type=float, default=0.45)
    ap.add_argument("--lambda-prog", type=float, default=0.25)
    ap.add_argument("--prog-margin", type=float, default=0.08)
    ap.add_argument("--lambda-anchor", type=float, default=0.15)
    ap.add_argument("--extrap-t5-prob", type=float, default=0.20)
    ap.add_argument("--no-trunc-rejected", action="store_true", help="Drop pairs if either chosen or rejected exceeds max_seq_len (preserves EOS symmetrically)")
    ap.add_argument("--align-sft-aux", type=int, default=1, help="Use exact same multi-loop CE / L_prog / L_anchor formulation as train_sft.py")
    ap.add_argument("--filter-ids-file", default="", help="Optional JSON list of pair IDs for exact matched-problem training")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda:0")

    rows = read_jsonl(args.data)
    if args.filter_ids_file:
        allowed = set(json.loads(Path(args.filter_ids_file).read_text(encoding="utf-8")))
        rows = [r for r in rows if str(r.get("id", "")) in allowed]
    model, tok = load_model_and_tokenizer(
        args.model, device=device, dtype=torch.bfloat16, total_ut_steps=4, gradient_checkpointing=False
    )
    ouro_flag = is_ouro_model(model)
    if ouro_flag and hasattr(model, "model") and hasattr(model.model, "early_exit_gate"):
        for p in model.model.early_exit_gate.parameters():
            p.requires_grad = False

    lm_head = get_lm_head(model)
    samples: list[dict[str, Any]] = []
    for r in rows:
        enc = encode_pair(r, tok, args.max_seq_len, no_trunc_rejected=args.no_trunc_rejected)
        if enc is not None:
            samples.append(enc)
    print(f"[train_v3_dpo] encoded {len(samples)}/{len(rows)} pairs (max_seq={args.max_seq_len}, no_trunc_rej={args.no_trunc_rejected})", flush=True)

    # Phase A: Precompute length-normalized reference log-probs once (no dual model VRAM!)
    t0 = time.time()
    model.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i, s in enumerate(samples):
            p_len = len(s["p_ids"])
            pos_seq = s["p_ids"] + s["pos_ids"]
            neg_seq = s["p_ids"] + s["neg_ids"]

            inp_p = torch.tensor([pos_seq[:-1]], dtype=torch.long, device=device)
            tgt_p = torch.tensor(s["pos_ids"], dtype=torch.long, device=device)
            hp, _ = forward_all_loops(model, inp_p, use_cache=False)
            nll_p = chunked_token_nll(lm_head, hp[-1][0, p_len - 1 : len(pos_seq) - 1], tgt_p, chunk_size=512)
            s["ref_logp_pos"] = float(-nll_p.mean().item())

            inp_n = torch.tensor([neg_seq[:-1]], dtype=torch.long, device=device)
            tgt_n = torch.tensor(s["neg_ids"], dtype=torch.long, device=device)
            hn, _ = forward_all_loops(model, inp_n, use_cache=False)
            nll_n = chunked_token_nll(lm_head, hn[-1][0, p_len - 1 : len(neg_seq) - 1], tgt_n, chunk_size=512)
            s["ref_logp_neg"] = float(-nll_n.mean().item())

            if (i + 1) % 400 == 0:
                print(f"  [ref_cache] {i+1}/{len(samples)} ({time.time()-t0:.1f}s)", flush=True)

    print(f"[train_v3_dpo] ref_logps cached in {(time.time()-t0)/60.0:.2f}m", flush=True)
    torch.cuda.empty_cache()

    # Phase B: Loop-Aligned RFT + Exact Decoupled DPO Training
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    model.train()

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    steps_per_epoch = max(1, math.ceil(len(samples) / float(args.grad_accum)))
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(5, int(0.06 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    t_train = time.time()
    opt_step = 0
    history: list[dict[str, Any]] = []

    for epoch in range(args.epochs):
        rng = random.Random(args.seed + epoch)
        order = list(range(len(samples)))
        rng.shuffle(order)

        opt.zero_grad(set_to_none=True)
        acc_sft = 0.0
        acc_dpo = 0.0
        acc_prog = 0.0
        acc_anc = 0.0
        acc_margin = 0.0
        micro = 0

        for idx_i, s_idx in enumerate(order):
            cur_group_size = min(args.grad_accum, len(order) - (idx_i // args.grad_accum) * args.grad_accum)
            s = samples[s_idx]
            p_len = len(s["p_ids"])
            pos_seq = s["p_ids"] + s["pos_ids"]
            neg_seq = s["p_ids"] + s["neg_ids"]

            inp_p = torch.tensor([pos_seq[:-1]], dtype=torch.long, device=device)
            tgt_p = torch.tensor(s["pos_ids"], dtype=torch.long, device=device)
            ans_slice_p = slice(p_len - 1, len(pos_seq) - 1)

            inp_n = torch.tensor([neg_seq[:-1]], dtype=torch.long, device=device)
            tgt_n = torch.tensor(s["neg_ids"], dtype=torch.long, device=device)
            ans_slice_n = slice(p_len - 1, len(neg_seq) - 1)

            # 1. Cheap no_grad pass on rejected to compute exact DPO scalar weight w = -beta * alpha_dpo * sigmoid(-delta)
            model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                hn_ng, _ = forward_all_loops(model, inp_n, use_cache=False)
                nll_n_val = chunked_token_nll(lm_head, hn_ng[-1][0, ans_slice_n], tgt_n, chunk_size=512)
                pol_logp_neg_val = float(-nll_n_val.mean().item())
                del hn_ng, nll_n_val
            model.train()

            # 2. Forward & backward on chosen (y+) with multi-loop CE + L_prog + L_anchor + 20% T=5 extrap + DPO positive term
            do_t5 = ouro_flag and args.extrap_t5_prob > 0.0 and (rng.random() < args.extrap_t5_prob)
            if do_t5:
                set_ouro_ut_steps(model, 5)
            try:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    hp, _ = forward_all_loops(model, inp_p, use_cache=False)
                    idx_r4 = 3 if (ouro_flag and len(hp) >= 4) else -1
                    nll_r4 = chunked_token_nll(lm_head, hp[idx_r4][0, ans_slice_p], tgt_p, chunk_size=512)
                    pol_logp_pos = -nll_r4.mean()

                    if ouro_flag and len(hp) >= 4:
                        nll_r2 = chunked_token_nll(lm_head, hp[1][0, ans_slice_p], tgt_p, chunk_size=512)
                        nll_r3 = chunked_token_nll(lm_head, hp[2][0, ans_slice_p], tgt_p, chunk_size=512)
                        if args.align_sft_aux:
                            l_sft = 0.75 * nll_r4.mean() + 0.25 * nll_r3.mean()
                        else:
                            l_sft = 0.70 * nll_r4.mean() + 0.15 * nll_r2.mean() + 0.15 * nll_r3.mean()
                    else:
                        nll_r2 = nll_r3 = nll_r4
                        l_sft = nll_r4.mean()

                    # Monotonic cross-loop progress loss on math payload spans (detach earlier loop so it never pushes earlier NLL up!)
                    l_prog = l_sft.new_zeros(())
                    if ouro_flag and args.lambda_prog > 0.0 and len(hp) >= 4:
                        pmask = torch.tensor(s["prog_tok"], dtype=torch.bool, device=device)
                        if pmask.any():
                            d23 = F.relu(nll_r3[pmask] - nll_r2[pmask].detach() + args.prog_margin).mean()
                            d34 = F.relu(nll_r4[pmask] - nll_r3[pmask].detach() + args.prog_margin).mean()
                            if args.align_sft_aux:
                                l_prog = 0.5 * (d23 + d34)
                            else:
                                nll_r1 = chunked_token_nll(lm_head, hp[0][0, ans_slice_p], tgt_p, chunk_size=512)
                                d12 = F.relu(nll_r2[pmask] - nll_r1[pmask].detach() + 0.5 * args.prog_margin).mean()
                                l_prog = (d12 + d23 + d34) / 3.0
                            if do_t5 and len(hp) >= 5:
                                nll_r5 = chunked_token_nll(lm_head, hp[4][0, ans_slice_p], tgt_p, chunk_size=512)
                                l_prog = l_prog + 0.25 * F.relu(nll_r5[pmask] - nll_r4[pmask].detach() + 0.02).mean()

                    # Fixed-point anchor loss (strictly masked by amask on BOTH T=4 and T=5!)
                    l_anc = l_sft.new_zeros(())
                    if ouro_flag and args.lambda_anchor > 0.0 and len(hp) >= 4:
                        amask = torch.tensor(s["anchor_tok"], dtype=torch.bool, device=device)
                        if amask.any():
                            if args.align_sft_aux:
                                kl_23 = chunked_kl_anchor(
                                    lm_head, hp[1][0, ans_slice_p][amask], hp[2][0, ans_slice_p][amask], chunk_size=256
                                )
                                kl_34 = chunked_kl_anchor(
                                    lm_head, hp[2][0, ans_slice_p][amask], hp[3][0, ans_slice_p][amask], chunk_size=256
                                )
                                l_anc = 0.5 * (kl_23 + kl_34)
                            else:
                                l_anc = chunked_kl_anchor(
                                    lm_head, hp[1][0, ans_slice_p][amask], hp[3][0, ans_slice_p][amask], chunk_size=256
                                )
                            if do_t5 and len(hp) >= 5:
                                l_t5 = chunked_kl_anchor(
                                    lm_head, hp[3][0, ans_slice_p][amask], hp[4][0, ans_slice_p][amask], chunk_size=256
                                )
                                l_anc = l_anc + 0.5 * l_t5

                    # Exact decoupled DPO gradient scalar w = -beta * alpha_dpo * sigmoid(-delta)
                    delta = args.beta * ((float(pol_logp_pos.detach().item()) - s["ref_logp_pos"]) - (pol_logp_neg_val - s["ref_logp_neg"]))
                    delta_clamped = max(-20.0, min(20.0, delta))
                    dpo_loss_val = math.log1p(math.exp(-delta_clamped))
                    sig_neg = 1.0 / (1.0 + math.exp(delta_clamped))  # sigmoid(-delta)
                    w_dpo = -args.beta * args.alpha_dpo * sig_neg

                    loss_pos = (
                        args.alpha_sft * l_sft
                        + args.lambda_prog * l_prog
                        + args.lambda_anchor * l_anc
                        + w_dpo * pol_logp_pos
                    ) / float(cur_group_size)
                loss_pos.backward()
            finally:
                if do_t5:
                    set_ouro_ut_steps(model, 4)

            # 3. Forward & backward on rejected (y-) for exact DPO negative term (-w_dpo * pol_logp_neg)
            if args.alpha_dpo > 0.0 and abs(w_dpo) > 1e-6:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    hn, _ = forward_all_loops(model, inp_n, use_cache=False)
                    idx_rn = 3 if (ouro_flag and len(hn) >= 4) else -1
                    nll_n = chunked_token_nll(lm_head, hn[idx_rn][0, ans_slice_n], tgt_n, chunk_size=512)
                    pol_logp_neg = -nll_n.mean()
                    loss_neg = (-w_dpo * pol_logp_neg) / float(cur_group_size)
                loss_neg.backward()

            acc_sft += float(l_sft.detach().item())
            acc_dpo += dpo_loss_val
            acc_prog += float(l_prog.detach().item())
            acc_anc += float(l_anc.detach().item())
            acc_margin += delta
            micro += 1

            if micro == args.grad_accum or (idx_i + 1) == len(order):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % 10 == 0 or opt_step == 1 or opt_step == total_steps:
                    rec = {
                        "step": opt_step,
                        "total_steps": total_steps,
                        "sft": round(acc_sft / micro, 4),
                        "dpo": round(acc_dpo / micro, 4),
                        "prog": round(acc_prog / micro, 4),
                        "anc": round(acc_anc / micro, 4),
                        "margin": round(acc_margin / micro, 3),
                        "lr": round(sched.get_last_lr()[0], 8),
                        "elapsed_min": round((time.time() - t_train) / 60.0, 2),
                    }
                    history.append(rec)
                    print(f"[v3_dpo] {json.dumps(rec)}", flush=True)
                acc_sft = acc_dpo = acc_prog = acc_anc = acc_margin = 0.0
                micro = 0

    out_p = Path(args.output_dir)
    save_pretrained_with_remote_code(model, tok, args.model, out_p)
    summary_obj = {
        "base_model": args.model,
        "pairs": len(samples),
        "opt_steps": opt_step,
        "wall_minutes": round((time.time() - t0) / 60.0, 2),
        "history_tail": history[-15:],
    }
    (out_p / "v3_dpo_summary.json").write_text(json.dumps(summary_obj, indent=2), encoding="utf-8")
    (out_p / "train_summary.json").write_text(json.dumps(summary_obj, indent=2), encoding="utf-8")
    print(f"[train_v3_dpo] saved checkpoint -> {out_p} in {(time.time()-t0)/60.0:.1f}m", flush=True)


if __name__ == "__main__":
    main()
