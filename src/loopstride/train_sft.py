"""Module 3: LoopStride Supervised Fine-Tuning (supports Ouro multi-loop & Dense Qwen3 controls, 1-GPU or DDP)."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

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


def merge_shards_if_needed(data_path: Path) -> Path:
    if data_path.exists():
        return data_path
    stem = data_path.name.replace(".jsonl", "")
    shards = sorted(data_path.parent.glob(f"{stem}.shard*.jsonl"))
    if not shards:
        raise FileNotFoundError(f"Neither {data_path} nor shards found!")
    rows: list[dict[str, Any]] = []
    for sp in shards:
        rows.extend(read_jsonl(sp))
    from .grading import write_jsonl
    write_jsonl(data_path, rows)
    return data_path


def spans_to_token_mask(offsets: list[tuple[int, int]], spans: list[list[int]]) -> list[bool]:
    mask = [False] * len(offsets)
    if not spans:
        return mask
    for i, (ts, te) in enumerate(offsets):
        if te <= ts:
            continue
        mid = (ts + te) // 2
        for ss, se in spans:
            if ts < se and te > ss and (ss <= mid < se or (ts >= ss and te <= se)):
                mask[i] = True
                break
    return mask


class LoopStrideSFTDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tok: Any, max_seq_len: int = 2560):
        self.samples: list[dict[str, Any]] = []
        eos_str = tok.eos_token or "<|im_end|>"

        for r in rows:
            q = str(r["question"]).strip()
            ans_text = str(r["assistant_text"]).strip()
            if not ans_text.endswith(eos_str):
                ans_with_eos = ans_text + eos_str
            else:
                ans_with_eos = ans_text

            prompt_raw = format_chat_prompt_clean(tok, q + "\n\n" + INSTR_MATH)
            prompt_str, ans_with_eos = align_prompt_and_think_target(prompt_raw, ans_with_eos)

            p_ids = tok(prompt_str, add_special_tokens=False)["input_ids"]
            try:
                enc = tok(ans_with_eos, add_special_tokens=False, return_offsets_mapping=True)
                a_ids = enc["input_ids"]
                offsets = enc["offset_mapping"]
                prog_tok = spans_to_token_mask(offsets, r.get("prog_char_spans", []))
                anchor_tok = spans_to_token_mask(offsets, r.get("anchor_char_spans", []))
            except Exception:
                a_ids = tok(ans_with_eos, add_special_tokens=False)["input_ids"]
                prog_tok = [False] * len(a_ids)
                anchor_tok = [True] * len(a_ids)

            if len(p_ids) + len(a_ids) > max_seq_len or len(a_ids) < 4:
                continue

            input_ids = p_ids + a_ids
            # Shifted prediction targets: position t predicts input_ids[t+1]
            # Assistant tokens are at indices len(p_ids) .. len(input_ids)-1, predicted by positions len(p_ids)-1 .. len(input_ids)-2
            seq_len = len(input_ids) - 1
            labels = [-100] * seq_len
            prog_mask = [False] * seq_len
            anchor_mask = [False] * seq_len

            p_len = len(p_ids)
            for k in range(len(a_ids)):
                pred_pos = p_len - 1 + k
                if 0 <= pred_pos < seq_len:
                    labels[pred_pos] = a_ids[k]
                    prog_mask[pred_pos] = bool(prog_tok[k])
                    # EOS token is anchored too once answer is emitted
                    anchor_mask[pred_pos] = bool(anchor_tok[k]) or (k == len(a_ids) - 1)

            self.samples.append({
                "input_ids": input_ids[:-1],
                "labels": labels,
                "prog_mask": prog_mask,
                "anchor_mask": anchor_mask,
            })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]


def collate_sft(batch: list[dict[str, Any]], pad_id: int) -> dict[str, torch.Tensor]:
    max_len = max(len(x["input_ids"]) for x in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    prog_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    anchor_mask = torch.zeros((bsz, max_len), dtype=torch.bool)

    for i, x in enumerate(batch):
        L = len(x["input_ids"])
        input_ids[i, :L] = torch.tensor(x["input_ids"], dtype=torch.long)
        attention_mask[i, :L] = 1
        labels[i, :L] = torch.tensor(x["labels"], dtype=torch.long)
        prog_mask[i, :L] = torch.tensor(x["prog_mask"], dtype=torch.bool)
        anchor_mask[i, :L] = torch.tensor(x["anchor_mask"], dtype=torch.bool)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "prog_mask": prog_mask,
        "anchor_mask": anchor_mask,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--ut-steps", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=2560)
    ap.add_argument("--lambda-prog", type=float, default=0.25)
    ap.add_argument("--prog-margin", type=float, default=0.08)
    ap.add_argument("--lambda-anchor", type=float, default=0.15)
    ap.add_argument("--multi-loop-ce", type=int, default=1)
    ap.add_argument("--extrap-t5-prob", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-train-samples", type=int, default=0)
    ap.add_argument("--filter-ids-file", default="", help="Optional JSON list of allowed item IDs for exact matched-question controls")
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    is_ddp = local_rank >= 0
    if is_ddp:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        world_size = dist.get_world_size()
        rank = dist.get_rank()
    else:
        device = torch.device("cuda:0")
        world_size = 1
        rank = 0

    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    torch.cuda.manual_seed_all(args.seed + rank)

    data_path = merge_shards_if_needed(Path(args.data))
    rows = read_jsonl(data_path)
    if args.filter_ids_file:
        allowed_ids = set(json.loads(Path(args.filter_ids_file).read_text(encoding="utf-8")))
        rows = [r for r in rows if str(r.get("id", "")) in allowed_ids]
    if args.max_train_samples > 0:
        rng = random.Random(args.seed)
        rng.shuffle(rows)
        rows = rows[: args.max_train_samples]

    model, tok = load_model_and_tokenizer(
        args.model,
        device=device,
        dtype=torch.bfloat16,
        total_ut_steps=args.ut_steps,
        gradient_checkpointing=True,
    )
    ouro_flag = is_ouro_model(model)
    # Freeze unused early_exit_gate so DDP never complains about unused parameters!
    if ouro_flag and hasattr(model, "model") and hasattr(model.model, "early_exit_gate"):
        for p in model.model.early_exit_gate.parameters():
            p.requires_grad = False

    ds = LoopStrideSFTDataset(rows, tok, max_seq_len=args.max_seq_len)
    if rank == 0:
        print(
            f"[train_sft] model={Path(args.model).name} is_ouro={ouro_flag} "
            f"samples={len(ds)} world_size={world_size} lr={args.lr} "
            f"lambda_prog={args.lambda_prog} lambda_anchor={args.lambda_anchor}",
            flush=True,
        )

    sampler = DistributedSampler(ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed) if is_ddp else None
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        collate_fn=lambda b: collate_sft(b, pad_id),
        drop_last=True,
    )

    if is_ddp:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))

    steps_per_epoch = max(1, len(loader) // args.grad_accum)
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(5, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    lm_head = get_lm_head(model)

    model.train()
    t0 = time.time()
    opt_step = 0
    history: list[dict[str, Any]] = []

    for epoch in range(args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        optimizer.zero_grad(set_to_none=True)
        accum_ce = 0.0
        accum_prog = 0.0
        accum_anc = 0.0
        micro_count = 0

        for step_idx, batch in enumerate(loader):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            prog_mask = batch["prog_mask"].to(device, non_blocking=True)
            anchor_mask = batch["anchor_mask"].to(device, non_blocking=True)

            raw_m = model.module if hasattr(model, "module") else model
            run_extrap = (
                ouro_flag
                and (not is_ddp)
                and args.extrap_t5_prob > 0.0
                and args.lambda_anchor > 0.0
                and random.random() < args.extrap_t5_prob
            )
            if run_extrap:
                set_ouro_ut_steps(model, args.ut_steps + 1)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_list, _ = forward_all_loops(model, input_ids, attention_mask=attention_mask, use_cache=False)
                if run_extrap:
                    set_ouro_ut_steps(model, args.ut_steps)

                valid_mask = labels != -100
                tgt_valid = labels[valid_mask]
                idx_main = args.ut_steps - 1 if (ouro_flag and len(h_list) >= args.ut_steps) else -1
                nll_final = chunked_token_nll(lm_head, h_list[idx_main][valid_mask], tgt_valid, chunk_size=512)
                if ouro_flag and args.multi_loop_ce and len(h_list) >= 4:
                    nll_r3_all = chunked_token_nll(lm_head, h_list[2][valid_mask], tgt_valid, chunk_size=512)
                    loss_ce = 0.75 * nll_final.mean() + 0.25 * nll_r3_all.mean()
                else:
                    loss_ce = nll_final.mean()

                loss_prog = loss_ce.new_zeros(())
                loss_anc = loss_ce.new_zeros(())

                if ouro_flag and len(h_list) >= 4:
                    if args.lambda_prog > 0.0 and prog_mask.any():
                        pm = prog_mask & valid_mask
                        if pm.any():
                            tgt_p = labels[pm]
                            nll_r2 = chunked_token_nll(lm_head, h_list[1][pm], tgt_p, chunk_size=256)
                            nll_r3 = chunked_token_nll(lm_head, h_list[2][pm], tgt_p, chunk_size=256)
                            nll_r4 = chunked_token_nll(lm_head, h_list[3][pm], tgt_p, chunk_size=256)
                            hinge_23 = F.relu(nll_r3 - nll_r2.detach() + args.prog_margin).mean()
                            hinge_34 = F.relu(nll_r4 - nll_r3.detach() + args.prog_margin).mean()
                            loss_prog = 0.5 * (hinge_23 + hinge_34)
                            if run_extrap and len(h_list) >= 5:
                                nll_r5 = chunked_token_nll(lm_head, h_list[4][pm], tgt_p, chunk_size=256)
                                loss_prog = loss_prog + 0.25 * F.relu(nll_r5 - nll_r4.detach() + 0.02).mean()

                    if args.lambda_anchor > 0.0 and anchor_mask.any():
                        am = anchor_mask & valid_mask
                        if am.any():
                            kl_23 = chunked_kl_anchor(lm_head, h_list[1][am], h_list[2][am], chunk_size=384)
                            kl_34 = chunked_kl_anchor(lm_head, h_list[2][am], h_list[3][am], chunk_size=384)
                            loss_anc = 0.5 * (kl_23 + kl_34)
                            if run_extrap and len(h_list) >= 5:
                                kl_45 = chunked_kl_anchor(lm_head, h_list[3][am], h_list[4][am], chunk_size=384)
                                loss_anc = loss_anc + 0.5 * kl_45

                total_loss = (loss_ce + args.lambda_prog * loss_prog + args.lambda_anchor * loss_anc) / args.grad_accum

            total_loss.backward()
            accum_ce += float(loss_ce.detach().item())
            accum_prog += float(loss_prog.detach().item())
            accum_anc += float(loss_anc.detach().item())
            micro_count += 1

            if (step_idx + 1) % args.grad_accum == 0 or (step_idx + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if rank == 0 and (opt_step % 20 == 0 or opt_step == 1 or opt_step == total_steps):
                    rec = {
                        "step": opt_step,
                        "total_steps": total_steps,
                        "epoch": epoch + 1,
                        "loss_ce": round(accum_ce / max(1, micro_count), 4),
                        "loss_prog": round(accum_prog / max(1, micro_count), 4),
                        "loss_anchor": round(accum_anc / max(1, micro_count), 4),
                        "lr": round(scheduler.get_last_lr()[0], 8),
                        "elapsed_min": round((time.time() - t0) / 60.0, 2),
                    }
                    history.append(rec)
                    print(f"[sft] {json.dumps(rec)}", flush=True)
                accum_ce = accum_prog = accum_anc = 0.0
                micro_count = 0

    if is_ddp:
        dist.barrier()

    if rank == 0:
        out_p = Path(args.output_dir)
        save_pretrained_with_remote_code(model, tok, args.model, out_p)
        meta = {
            "source_model": str(args.model),
            "data": str(data_path),
            "samples": len(ds),
            "epochs": args.epochs,
            "lr": args.lr,
            "lambda_prog": args.lambda_prog,
            "prog_margin": args.prog_margin,
            "lambda_anchor": args.lambda_anchor,
            "seed": args.seed,
            "wall_minutes": round((time.time() - t0) / 60.0, 2),
            "history_tail": history[-10:],
        }
        (out_p / "train_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[train_sft] saved checkpoint -> {out_p} in {meta['wall_minutes']} min", flush=True)

    if is_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
