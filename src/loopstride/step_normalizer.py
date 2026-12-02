"""Module 1: Self-Contained Atomic Step-Chain Normalizer (sharded vLLM Qwen3-8B).

Converts raw verbose <think> traces or competition LaTeX solutions into clean, self-contained
step chains [s_1, s_2, ..., s_M] WITHOUT skipping intermediate mathematical steps, so that deleting
any subset of intermediate steps yields a syntactically and mathematically coherent milestone chain.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

from .grading import extract_last_boxed, read_jsonl, verify_math_answer, write_jsonl

SYSTEM_PROMPT = r"""You are a precise mathematical derivation formatter.
Convert the given problem and reference solution into a sequence of self-contained atomic derivation steps.

STRICT RULES:
1. Keep EVERY algebraic, arithmetic, geometric, or logical micro-step from the solution (do NOT skip calculations yet), but remove conversational filler ("Okay, let's check", "Wait", "Hmm").
2. Each step MUST start on a new line with `⇒ ` and MUST be self-contained (no dangling pronouns like "divide the above by 2"; write explicit equations/statements such as `⇒ 2x = 8` then `⇒ x = 4`).
3. Whenever a step computes a value, expression, or relation, put the target quantity on the left and the computed result on the right of `=`, `\equiv`, `:`, or `->` (e.g., `⇒ Discriminant: Δ = 49 - 24 = 25`, `⇒ Root: x = 4`).
4. Output ONLY the `⇒ ` lines (between 3 and 25 steps), followed on the last line by `Final Answer: \\boxed{<exact_final_answer>}`."""


def parse_step_lines(text: str) -> tuple[list[str], str | None]:
    # Strip any accidental <think> wrapper
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1].strip()
    text = text.replace("<think>", "").strip()
    boxed = extract_last_boxed(text)
    steps: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.lower().startswith("final answer"):
            continue
        if line.startswith("⇒"):
            step_body = line.lstrip("⇒").strip()
        elif line.startswith("->") or line.startswith("→"):
            step_body = re.sub(r"^(?:->|→)\s*", "", line).strip()
        elif re.match(r"^(?:Step\s*\d+\s*[:.]|\d+[.)])\s+", line, re.I):
            step_body = re.sub(r"^(?:Step\s*\d+\s*[:.]|\d+[.)])\s+", "", line, flags=re.I).strip()
        else:
            continue
        # Remove trailing \boxed{} if accidentally placed inside step
        if step_body and len(step_body) >= 2:
            steps.append(step_body)
    return steps, boxed


def split_step_lhs_rhs(step: str) -> tuple[str, str]:
    """Split a self-contained step into (lhs_scaffold, rhs_payload) so stride probing tests pure computation."""
    # Prefer the LAST '=' or '\equiv' or '\approx' in the step (e.g. 'Δ = 49 - 24 = 25' -> lhs='Δ = 49 - 24 =', rhs=' 25')
    eq_positions = [m.end() for m in re.finditer(r"(?<![<>!])=(?!=)|\\equiv|\\approx|->", step)]
    if eq_positions:
        pos = eq_positions[-1]
        lhs = step[:pos].rstrip()
        rhs = " " + step[pos:].lstrip()
        if rhs.strip() and lhs.strip():
            return lhs, rhs
    # Fallback: colon ':'
    if ":" in step:
        idx = step.rfind(":") + 1
        if step[:idx].strip() and step[idx:].strip():
            return step[:idx].rstrip(), " " + step[idx:].lstrip()
    # Fallback: split at ~65% character boundary aligned to whitespace so final value/claim is in rhs
    tokens = step.split()
    if len(tokens) >= 3:
        cut = max(1, int(len(tokens) * 0.65))
        return " ".join(tokens[:cut]), " " + " ".join(tokens[cut:])
    half = max(1, len(step) // 2)
    return step[:half], step[half:]


def fallback_regex_steps(raw_solution: str, gold_answer: str) -> list[str]:
    """Deterministic fallback splitter if LLM formatting fails verification."""
    body = raw_solution
    if "<think>" in body and "</think>" in body:
        body = body.split("<think>", 1)[1].rsplit("</think>", 1)[0]
    raw_parts = re.split(r"\n+|(?<=[.。；;])\s+(?=[A-Z0-9\\$(])", body)
    filler_re = re.compile(r"^(?:okay|wait|hmm|let me|let's see|um|well)\b", re.I)
    steps: list[str] = []
    for p in raw_parts:
        s = p.strip()
        if len(s) < 4 or filler_re.search(s):
            continue
        if len(s) > 220:
            s = s[:220]
        steps.append(s)
        if len(steps) >= 20:
            break
    if len(steps) < 3:
        steps.append(f"Result = {gold_answer}")
    return steps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default="/data/ibu-bi-ai-share-disk/zk/model/Qwen3-8B")
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    args = ap.parse_args()

    rows = read_jsonl(args.input)
    shard_rows = [r for i, r in enumerate(rows) if i % args.num_shards == args.shard_id]
    print(f"[step_norm shard {args.shard_id}/{args.num_shards}] processing {len(shard_rows)} rows")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    llm = LLM(
        model=args.model,
        trust_remote_code=True,
        dtype="bfloat16",
        max_model_len=8192,
        gpu_memory_utilization=args.gpu_mem,
    )
    sp = SamplingParams(temperature=0.1, top_p=0.9, max_tokens=1200)

    prompts: list[str] = []
    for r in shard_rows:
        sol = str(r["raw_solution"])
        # Trim ultra-long rambling middle while keeping start + end of derivation
        if len(sol) > 7000:
            sol = sol[:3500] + "\n...\n" + sol[-3500:]
        user_msg = (
            f"Problem:\n{r['question']}\n\n"
            f"Reference Solution (Gold Answer: {r['answer']}):\n{sol}\n\n"
            f"Convert into atomic `⇒ ` steps ending with `Final Answer: \\boxed{{{r['answer']}}}`:"
        )
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        try:
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(p)

    t0 = time.time()
    outputs = llm.generate(prompts, sp)
    out_records: list[dict[str, Any]] = []
    n_llm_ok = 0
    n_fallback = 0

    for r, out in zip(shard_rows, outputs):
        gen_text = out.outputs[0].text
        steps, boxed = parse_step_lines(gen_text)
        gold = str(r["answer"]).strip()
        ans_ok = boxed is not None and verify_math_answer(f"\\boxed{{{boxed}}}", gold)
        if len(steps) >= 3 and ans_ok:
            n_llm_ok += 1
            final_ans = boxed
        else:
            steps = fallback_regex_steps(str(r["raw_solution"]), gold)
            final_ans = gold
            n_fallback += 1

        step_pairs = [split_step_lhs_rhs(s) for s in steps]
        out_records.append({
            "id": r["id"],
            "source": r.get("source", ""),
            "question": r["question"],
            "answer": gold,
            "final_boxed": final_ans,
            "steps": steps,
            "lhs_list": [ lp for lp, _ in step_pairs ],
            "rhs_list": [ rp for _, rp in step_pairs ],
            "num_steps": len(steps),
            "raw_solution_chars": len(str(r["raw_solution"])),
            "used_fallback": not (len(steps) >= 3 and ans_ok),
        })

    write_jsonl(args.output, out_records)
    print(
        f"[step_norm shard {args.shard_id}] done in {time.time()-t0:.1f}s: "
        f"llm_ok={n_llm_ok}, fallback={n_fallback}, saved={len(out_records)} -> {args.output}"
    )


if __name__ == "__main__":
    main()
