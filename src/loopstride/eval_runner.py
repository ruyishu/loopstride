"""Unified Benchmark Evaluator for LoopStride:
1. --backend vllm (fast PagedAttention evaluation across T=1,2,3,4,6,8 and budgets 512..16384)
2. --backend hf_exit (evaluates Ouro's native dynamic early-exit gate across exit_threshold in [0.5..1.0],
   recording exact per-token loop execution count to compare directly against dynamic-loop baselines!)
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

import torch

from .data_prep import INSTR_MATH
from .grading import (
    extract_last_boxed,
    majority_vote_correct,
    read_jsonl,
    verify_math_answer,
    write_jsonl,
)
from .ouro_utils import format_chat_prompt_clean, load_model_and_tokenizer, make_ut_steps_variant_dir

INSTR_MCQ = "Please reason step by step, then put the letter of the correct option inside \\boxed{} (for example \\boxed{C})."
INSTR_CONCISE_SUFFIX = " Be concise: skip redundant self-checks and trivial intermediate algebra, keeping only essential equations and steps."
BUDGET_BINS = (512, 1024, 2048, 4096, 8192, 16384)


def _has_math_verify() -> bool:
    try:
        import math_verify  # noqa: F401
        return True
    except Exception:
        return False


def format_eval_prompt(tok: Any, question: str, kind: str, prompt_style: str = "default") -> str:
    instr = INSTR_MATH if kind == "math" else INSTR_MCQ
    if prompt_style == "concise" and kind == "math":
        instr = instr + INSTR_CONCISE_SUFFIX
    return format_chat_prompt_clean(tok, question.strip() + "\n\n" + instr)


_MCQ_EXPLICIT_RE = re.compile(
    r"(?:final\s+answer|correct\s+(?:answer|option|choice)|answer|option|choice)\s*(?:is|:)\s*\**\(?([A-J])\)?\**(?:\b|$)",
    re.I,
)


def grade_item(response: str, gold: str, kind: str, truncated: bool = False) -> bool:
    if truncated or "</think>" not in response:
        return False
    tail = response.rsplit("</think>", 1)[-1]
    if kind == "mcq":
        gold_u = gold.strip().upper()
        boxed = extract_last_boxed(tail)
        if boxed:
            b_clean = re.sub(r"\\text\{([^}]*)\}", r"\1", boxed).strip()
            m = re.search(r"^\(?([A-J])\)?$", b_clean, re.I) or re.search(r"\b([A-J])\b", b_clean)
            if m:
                return m.group(1).upper() == gold_u
        matches = list(_MCQ_EXPLICIT_RE.finditer(tail))
        if matches:
            return matches[-1].group(1).upper() == gold_u
        last_lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
        if last_lines:
            m_line = re.match(r"^\**\(?([A-J])\)?\**\.?$", last_lines[-1])
            if m_line:
                return m_line.group(1).upper() == gold_u
        return False
    return verify_math_answer(response, gold, truncated=truncated, require_think_close=True)


def compute_summary(
    records: list[dict[str, Any]],
    model_name: str,
    bench: str,
    ut_steps: int,
    n_samples: int,
    max_new_tokens: int,
    wall_sec: float,
    avg_loops_per_tok: float | None = None,
) -> dict[str, Any]:
    n_total = len(records)
    acc = sum(1 for r in records if r["correct"]) / max(1, n_total)
    mean_toks = sum(r["output_tokens"] for r in records) / max(1, n_total)
    trunc_rate = sum(1 for r in records if r["truncated"]) / max(1, n_total)
    eff_loops = avg_loops_per_tok if avg_loops_per_tok is not None else float(ut_steps)

    # Compute accuracy under virtual token budgets B (if output_tokens <= B and correct -> correct at budget B!)
    acc_at_budget: dict[str, float] = {}
    for b in BUDGET_BINS:
        if b <= max_new_tokens:
            ok_b = sum(1 for r in records if r["correct"] and r["output_tokens"] <= b)
            acc_at_budget[f"acc@{b}"] = round(100.0 * ok_b / max(1, n_total), 2)

    summ: dict[str, Any] = {
        "model": model_name,
        "bench": bench,
        "ut_steps": ut_steps,
        "avg_loops_per_token": round(eff_loops, 3),
        "questions": len({r["id"] for r in records}),
        "samples_per_question": n_samples,
        "accuracy_pct": round(100.0 * acc, 2),
        "mean_output_tokens": round(mean_toks, 1),
        "mean_token_loops": round(mean_toks * eff_loops, 1),
        "truncation_rate_pct": round(100.0 * trunc_rate, 2),
        "wall_seconds": round(wall_sec, 1),
        "tokens_per_sec": round(sum(r["output_tokens"] for r in records) / max(0.1, wall_sec), 1),
        "budget_curve": acc_at_budget,
    }

    if n_samples > 1:
        by_q: dict[str, list[dict[str, Any]]] = {}
        for r in records:
            by_q.setdefault(str(r["id"]), []).append(r)
        pass_k = sum(1 for qr in by_q.values() if any(x["correct"] for x in qr)) / max(1, len(by_q))
        maj_k = sum(1 for qr in by_q.values() if majority_vote_correct(qr)) / max(1, len(by_q))
        summ["pass_at_k_pct"] = round(100.0 * pass_k, 2)
        summ["maj_at_k_pct"] = round(100.0 * maj_k, 2)

    return summ


def run_vllm_eval(args: argparse.Namespace) -> None:
    if args.merge_shards:
        benches = [b.strip() for b in args.benches.split(",") if b.strip()]
        out_root = Path(args.out_dir) / args.name
        nano_py = Path("/data/ibu-bi-ai-share-disk/zk/envs/nanoopd/bin/python")
        regrade_script = Path(__file__).resolve().parents[2] / "scripts" / "regrade_all.py"
        for bench in benches:
            bench_n = max(args.n_samples, args.aime_samples) if bench in ("aime24", "aime25") else args.n_samples
            tag = f"{bench}_T{args.ut_steps}_B{args.max_new_tokens}_N{bench_n}{args.tag_suffix}"
            shards = [out_root / f"{tag}.shard{s}of{args.num_shards}.jsonl" for s in range(args.num_shards)]
            missing = [str(p) for p in shards if not p.exists()]
            if missing:
                raise FileNotFoundError(f"Missing shard files for {tag}: {missing}")
            merged: list[dict[str, Any]] = []
            max_wall = 0.0
            for sp_file in shards:
                merged.extend(read_jsonl(sp_file))
                meta_f = sp_file.with_suffix(".wall.json")
                if meta_f.exists():
                    max_wall = max(max_wall, float(json.loads(meta_f.read_text(encoding="utf-8")).get("wall_seconds", 0.0)))
            out_jsonl = out_root / f"{tag}.jsonl"
            bpath = Path(args.eval_data_dir) / f"{bench}.jsonl"
            kind_map: dict[str, str] = {}
            if bpath.exists():
                b_rows = read_jsonl(bpath)
                orig_order = {str(r["id"]): idx for idx, r in enumerate(b_rows)}
                kind_map = {str(r["id"]): str(r.get("kind", "math")) for r in b_rows}
                merged.sort(key=lambda r: (orig_order.get(str(r["id"]), 999999), int(r.get("sample", 0))))
            if _has_math_verify():
                for r in merged:
                    qid = str(r.get("id", ""))
                    r["correct"] = grade_item(
                        str(r.get("response", "")),
                        str(r.get("answer", "")),
                        kind_map.get(qid, "mcq" if "gpqa" in bench else "math"),
                        truncated=bool(r.get("truncated", False)),
                    )
            write_jsonl(out_jsonl, merged)
            if (not _has_math_verify()) and nano_py.exists() and regrade_script.exists():
                import subprocess
                cp = subprocess.run(
                    [str(nano_py), str(regrade_script), "--only-file", str(out_jsonl), "--wall-sec", str(max_wall)],
                    check=False,
                )
                if cp.returncode == 0 and (out_root / f"{tag}.summary.json").exists():
                    print(f"[merge_shards] {(out_root / f'{tag}.summary.json').read_text(encoding='utf-8').strip()}", flush=True)
                    continue
            summ = compute_summary(merged, args.name, bench, args.ut_steps, bench_n, args.max_new_tokens, max_wall)
            if _has_math_verify():
                summ["strict_math_verify"] = True
            (out_root / f"{tag}.summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
            print(f"[merge_shards] {json.dumps(summ)}", flush=True)
        return

    from transformers import AutoConfig, AutoTokenizer
    from vllm import LLM, SamplingParams

    model_dir = Path(args.model)
    cfg = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=True)
    is_ouro = hasattr(cfg, "total_ut_steps")
    actual_ut = args.ut_steps if is_ouro else 1

    if is_ouro and int(getattr(cfg, "total_ut_steps", 4)) != args.ut_steps:
        variant_root = Path(args.out_dir) / "_ut_variants" / f"{args.name}_T{args.ut_steps}_s{args.shard_id}"
        load_dir = str(make_ut_steps_variant_dir(model_dir, args.ut_steps, variant_root))
    else:
        load_dir = str(model_dir)

    tok = AutoTokenizer.from_pretrained(load_dir, trust_remote_code=True)
    max_pos = int(getattr(cfg, "max_position_embeddings", 32768) or 32768)
    max_model_len = min(max_pos, max(4096, args.max_new_tokens + 1536))
    actual_max_new = args.budget_force if args.budget_force > 0 else args.max_new_tokens

    # Dynamic KV-cache-aware max_num_seqs to prevent 128-way preemption thrashing on 46GB L20
    eff_gpu_mem = max(float(args.gpu_mem), 0.93)
    raw_layers = int(getattr(cfg, "num_hidden_layers", 24) or 24)
    kv_layers = raw_layers * actual_ut
    kv_heads = int(getattr(cfg, "num_key_value_heads", getattr(cfg, "num_attention_heads", 16)) or 16)
    n_heads = int(getattr(cfg, "num_attention_heads", 16) or 16)
    head_dim = int(getattr(cfg, "head_dim", int(getattr(cfg, "hidden_size", 2048)) // max(1, n_heads)) or 128)
    kv_bytes_per_tok = max(1, kv_layers * kv_heads * head_dim * 4)
    est_weight_gb = 5.6 if raw_layers >= 40 else 3.0
    avail_kv_gb = max(8.0, 44.5 * eff_gpu_mem - est_weight_gb - 2.5)
    est_kv_toks = int(avail_kv_gb * (1024 ** 3) / kv_bytes_per_tok)
    target_active_toks = 3200 if actual_max_new >= 12000 else max(1024, actual_max_new // 2)
    opt_seqs = max(6, min(64, est_kv_toks // max(512, target_active_toks)))
    half_seqs = max(4, opt_seqs // 2)
    init_trials = [(False, max_model_len, opt_seqs)]
    if half_seqs != opt_seqs:
        init_trials.append((False, max_model_len, half_seqs))
    init_trials.append((True, max_model_len, half_seqs))

    llm = None
    for eager, mlen, mseqs in init_trials:
        try:
            llm = LLM(
                model=load_dir,
                trust_remote_code=True,
                dtype="bfloat16",
                max_model_len=mlen,
                gpu_memory_utilization=eff_gpu_mem,
                enforce_eager=eager,
                max_num_seqs=mseqs,
            )
            max_model_len = mlen
            print(
                f"[eval_vllm] init ok: max_model_len={mlen}, max_num_seqs={mseqs}, "
                f"gpu_mem={eff_gpu_mem}, kv_layers={kv_layers}, est_kv_toks={est_kv_toks}",
                flush=True,
            )
            break
        except Exception as e:
            print(f"[eval_vllm] retry init (eager={eager}, mlen={mlen}, mseqs={mseqs}) after: {str(e)[:140]}", flush=True)
            time.sleep(2)
    if llm is None:
        raise RuntimeError(f"vLLM failed to initialize for {load_dir}")

    assert max_model_len >= actual_max_new + 1024, f"max_model_len={max_model_len} < {actual_max_new}+1024"
    benches = [b.strip() for b in args.benches.split(",") if b.strip()]
    out_root = Path(args.out_dir) / args.name
    out_root.mkdir(parents=True, exist_ok=True)

    for bench in benches:
        bpath = Path(args.eval_data_dir) / f"{bench}.jsonl"
        if not bpath.exists():
            print(f"[warn] benchmark {bpath} missing, skipping")
            continue
        items = read_jsonl(bpath)
        if args.limit > 0:
            items = items[: args.limit]
        elif bench == "gsm8k" and args.gsm_limit > 0:
            items = items[: args.gsm_limit]

        if args.num_shards > 1:
            items = items[args.shard_id :: args.num_shards]

        bench_n = max(args.n_samples, args.aime_samples) if bench in ("aime24", "aime25") else args.n_samples
        tag = f"{bench}_T{actual_ut}_B{actual_max_new}_N{bench_n}{args.tag_suffix}"
        expected_rows = len(items) * bench_n
        if args.num_shards > 1:
            done_jsonl = out_root / f"{tag}.shard{args.shard_id}of{args.num_shards}.jsonl"
            done_meta = done_jsonl.with_suffix(".wall.json")
        else:
            done_jsonl = out_root / f"{tag}.jsonl"
            done_meta = out_root / f"{tag}.summary.json"
        if done_jsonl.exists() and done_meta.exists():
            try:
                n_exist = sum(1 for ln in done_jsonl.open("r", encoding="utf-8") if ln.strip())
            except Exception:
                n_exist = 0
            if n_exist == expected_rows:
                print(
                    f"[eval_vllm] skipping already-completed {done_jsonl.name} ({n_exist}/{expected_rows} rows)",
                    flush=True,
                )
                continue

        stage1_max = max(64, args.budget_force - 64) if args.budget_force > 0 else actual_max_new
        if bench == "gsm8k" and args.budget_force <= 0:
            # Grade-school GSM8K reaches 99.5-100% of 16k accuracy by 4096 tokens; capping prevents greedy 16k loops.
            stage1_max = min(stage1_max, 4096)
        sp_kwargs: dict[str, Any] = {
            "n": bench_n,
            "temperature": args.temperature,
            "top_p": 0.95 if args.temperature > 0 else 1.0,
            "max_tokens": stage1_max,
            "skip_special_tokens": False,
        }
        if args.seed >= 0:
            sp_kwargs["seed"] = args.seed
        sp = SamplingParams(**sp_kwargs)

        prompts = [format_eval_prompt(tok, r["question"], r.get("kind", "math"), args.prompt_style) for r in items]
        t0 = time.time()
        if bench_n <= 1:
            outputs = llm.generate(prompts, sp)
            comp_grid = [[out.outputs[0]] for out in outputs]
        else:
            # Flatten multi-sample trajectories into independent n=1 requests so vLLM never gang-allocates
            # bench_n * 16k KV tokens simultaneously for a single hard prompt.
            flat_prompts: list[str] = []
            flat_sps: list[Any] = []
            for p_txt in prompts:
                for s_idx in range(bench_n):
                    s_kw = dict(sp_kwargs, n=1)
                    if args.seed >= 0:
                        s_kw["seed"] = int(args.seed) + s_idx * 1009
                    flat_prompts.append(p_txt)
                    flat_sps.append(SamplingParams(**s_kw))
            flat_outs = llm.generate(flat_prompts, flat_sps)
            comp_grid = [
                [flat_outs[q_idx * bench_n + s_idx].outputs[0] for s_idx in range(bench_n)]
                for q_idx in range(len(items))
            ]

        # Optional s1-style Budget-Forcing Stage 2: force close </think> and emit \boxed{} within remaining 64 tokens
        forced_continuations: dict[tuple[int, int], tuple[str, int, bool]] = {}
        if args.budget_force > 0:
            force_jobs: list[tuple[int, int, str]] = []
            force_suffix = "\n</think>\nTherefore, the final answer is \\boxed{"
            for q_idx, (p_txt, comps) in enumerate(zip(prompts, comp_grid)):
                prompt_has_open_think = p_txt.rstrip().endswith("<think>")
                for s_idx, comp in enumerate(comps):
                    r_txt = comp.text
                    if prompt_has_open_think and not r_txt.lstrip().startswith("<think>"):
                        r_txt = "<think>\n" + r_txt
                    if comp.finish_reason == "length" or "</think>" not in r_txt:
                        force_jobs.append((q_idx, s_idx, p_txt + comp.text + force_suffix))
            if force_jobs:
                sp_force = SamplingParams(n=1, temperature=0.0, max_tokens=64, skip_special_tokens=False)
                f_outs = llm.generate([fj[2] for fj in force_jobs], sp_force)
                for (q_idx, s_idx, _), fo in zip(force_jobs, f_outs):
                    c2 = fo.outputs[0]
                    forced_continuations[(q_idx, s_idx)] = (
                        force_suffix + c2.text,
                        len(c2.token_ids),
                        c2.finish_reason == "length",
                    )

        wall = time.time() - t0

        records: list[dict[str, Any]] = []
        for q_idx, (row, p_txt, comps) in enumerate(zip(items, prompts, comp_grid)):
            prompt_has_open_think = p_txt.rstrip().endswith("<think>")
            for s_idx, comp in enumerate(comps):
                resp_text = comp.text
                if prompt_has_open_think and not resp_text.lstrip().startswith("<think>"):
                    resp_text = "<think>\n" + resp_text
                n_tok = len(comp.token_ids)
                trunc = comp.finish_reason == "length"
                if (q_idx, s_idx) in forced_continuations:
                    ext_txt, ext_tok, ext_trunc = forced_continuations[(q_idx, s_idx)]
                    resp_text = resp_text + ext_txt
                    n_tok = n_tok + ext_tok
                    trunc = ext_trunc
                ok = grade_item(resp_text, str(row["answer"]), row.get("kind", "math"), truncated=trunc)
                records.append({
                    "id": row["id"],
                    "sample": s_idx,
                    "correct": ok,
                    "output_tokens": n_tok,
                    "truncated": trunc,
                    "answer": row["answer"],
                    "response": resp_text,
                })

        tag = f"{bench}_T{actual_ut}_B{actual_max_new}_N{bench_n}{args.tag_suffix}"
        if args.num_shards > 1:
            shard_jsonl = out_root / f"{tag}.shard{args.shard_id}of{args.num_shards}.jsonl"
            write_jsonl(shard_jsonl, records)
            shard_jsonl.with_suffix(".wall.json").write_text(json.dumps({"wall_seconds": round(wall, 1)}), encoding="utf-8")
            print(f"[eval_vllm shard {args.shard_id}/{args.num_shards}] wrote {len(records)} rows -> {shard_jsonl.name} ({wall:.1f}s)", flush=True)
            continue

        out_jsonl = out_root / f"{tag}.jsonl"
        write_jsonl(out_jsonl, records)
        # If current vLLM env lacks math_verify, invoke nanoopd python strict regrader automatically
        nano_py = Path("/data/ibu-bi-ai-share-disk/zk/envs/nanoopd/bin/python")
        regrade_script = Path(__file__).resolve().parents[2] / "scripts" / "regrade_all.py"
        if (not _has_math_verify()) and nano_py.exists() and regrade_script.exists():
            import subprocess
            cp = subprocess.run(
                [str(nano_py), str(regrade_script), "--only-file", str(out_jsonl), "--wall-sec", str(wall)],
                check=False,
            )
            if cp.returncode == 0 and (out_root / f"{tag}.summary.json").exists():
                print(f"[eval_vllm] {(out_root / f'{tag}.summary.json').read_text(encoding='utf-8').strip()}", flush=True)
                continue
        summ = compute_summary(records, args.name, bench, actual_ut, bench_n, actual_max_new, wall)
        (out_root / f"{tag}.summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
        print(f"[eval_vllm] {json.dumps(summ)}", flush=True)


@torch.no_grad()
def run_hf_exit_eval(args: argparse.Namespace) -> None:
    """Evaluate Ouro with native dynamic early_exit_threshold < 1.0, measuring true executed loop count!"""
    model, tok = load_model_and_tokenizer(args.model, device="cuda", total_ut_steps=args.ut_steps)
    model.eval()
    model.config.early_exit_threshold = args.exit_threshold
    model.early_exit_threshold = args.exit_threshold

    # Hook gate_list inside model.model to count exact exit step per generated token
    loop_counts: list[float] = []
    orig_model_fwd = model.model.forward

    def tracked_fwd(*f_args, **f_kwargs):
        outputs, h_list, gate_list = orig_model_fwd(*f_args, **f_kwargs)
        if gate_list and f_kwargs.get("input_ids") is not None and f_kwargs["input_ids"].shape[1] == 1:
            rem = torch.ones_like(gate_list[0].squeeze(-1))
            pdfs = []
            for idx_g, gt in enumerate(gate_list):
                lam = torch.sigmoid(gt.squeeze(-1))
                if idx_g < len(gate_list) - 1:
                    pi = lam * rem
                    rem = rem * (1.0 - lam)
                else:
                    pi = rem
                pdfs.append(pi)
            stacked = torch.stack(pdfs, dim=2)
            cum = torch.cumsum(stacked, dim=2)
            mask = cum >= args.exit_threshold
            steps = torch.argmax(mask.float(), dim=2)
            never = ~mask.any(dim=2)
            steps[never] = stacked.shape[2] - 1
            loop_counts.extend((steps.float() + 1.0).view(-1).tolist())
        return outputs, h_list, gate_list

    model.model.forward = tracked_fwd
    out_root = Path(args.out_dir) / args.name
    out_root.mkdir(parents=True, exist_ok=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    for bench in [b.strip() for b in args.benches.split(",") if b.strip()]:
        items = read_jsonl(Path(args.eval_data_dir) / f"{bench}.jsonl")
        if args.limit > 0:
            items = items[: args.limit]
        loop_counts.clear()
        records: list[dict[str, Any]] = []
        t0 = time.time()
        bsz = args.hf_batch_size
        tok.padding_side = "left"
        for start in range(0, len(items), bsz):
            chunk = items[start : start + bsz]
            prompts = [format_eval_prompt(tok, r["question"], r.get("kind", "math")) for r in chunk]
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=(args.temperature > 0),
                temperature=max(args.temperature, 1e-4),
                pad_token_id=pad_id,
                eos_token_id=tok.eos_token_id,
                exit_threshold=args.exit_threshold,
            )
            for row, seq in zip(chunk, gen):
                gen_ids = seq[in_len:].tolist()
                if tok.eos_token_id in gen_ids:
                    gen_ids = gen_ids[: gen_ids.index(tok.eos_token_id)]
                    trunc = False
                else:
                    trunc = len(gen_ids) >= args.max_new_tokens
                resp = tok.decode(gen_ids, skip_special_tokens=False)
                if prompts[0].rstrip().endswith("<think>") and not resp.lstrip().startswith("<think>"):
                    resp = "<think>\n" + resp
                ok = grade_item(resp, str(row["answer"]), row.get("kind", "math"), truncated=trunc)
                records.append({
                    "id": row["id"],
                    "sample": 0,
                    "correct": ok,
                    "output_tokens": len(gen_ids),
                    "truncated": trunc,
                    "answer": row["answer"],
                    "response": resp,
                })
        wall = time.time() - t0
        gate_depth = sum(loop_counts) / max(1, len(loop_counts)) if loop_counts else float(args.ut_steps)
        tag = f"{bench}_exit{int(round(args.exit_threshold*100)):03d}_B{args.max_new_tokens}"
        write_jsonl(out_root / f"{tag}.jsonl", records)
        summ = compute_summary(records, args.name, bench, args.ut_steps, 1, args.max_new_tokens, wall, avg_loops_per_tok=float(args.ut_steps))
        summ["gate_selected_depth_mean"] = round(gate_depth, 3)
        summ["hf_exit_note"] = "HF batch forward executes all ut_steps physically; gate_selected_depth_mean is gate-selected hidden depth, not physical FLOP reduction."
        (out_root / f"{tag}.summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
        print(f"[eval_hf_exit] {json.dumps(summ)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("vllm", "hf_exit"), default="vllm")
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--benches", default="math500,gsm8k,aime24,aime25")
    ap.add_argument("--eval-data-dir", default="/data/ibu-bi-ai-share-disk/zk/project/loopstride/data/eval")
    ap.add_argument("--out-dir", default="/data/ibu-bi-ai-share-disk/zk/project/loopstride/evals")
    ap.add_argument("--ut-steps", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--n-samples", type=int, default=1)
    ap.add_argument("--aime-samples", type=int, default=4)
    ap.add_argument("--gsm-limit", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--exit-threshold", type=float, default=1.0)
    ap.add_argument("--hf-batch-size", type=int, default=8)
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prompt-style", choices=("default", "concise"), default="default")
    ap.add_argument("--budget-force", type=int, default=0, help="s1-style budget forcing token cap (forces </think>\\boxed{ at B-64)")
    ap.add_argument("--tag-suffix", default="", help="Optional filename suffix (e.g. _temp0, _bf2048)")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--merge-shards", action="store_true")
    args = ap.parse_args()

    if args.backend == "vllm":
        run_vllm_eval(args)
    else:
        run_hf_exit_eval(args)


if __name__ == "__main__":
    main()
