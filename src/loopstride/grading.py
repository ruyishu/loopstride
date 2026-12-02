"""Math answer extraction, strict post-</think> equivalence verification, Maj@K voting, and paired statistical tests."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import torch


def extract_last_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    i = idx + len("\\boxed{")
    depth = 1
    out: list[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip() if depth == 0 else None


def strip_thinking_prefix(response: str) -> str:
    if "</think>" in response:
        return response.rsplit("</think>", 1)[-1]
    return response


def _normalize_simple(ans: str) -> str:
    s = ans.strip()
    s = re.sub(r"^\$+|\$+$", "", s).strip()
    s = s.replace("\\left", "").replace("\\right", "").replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace(" ", "")
    s = re.sub(r"^\\text\{(.*)\}$", r"\1", s)
    return s


def verify_math_answer(
    response: str,
    gold_answer: str,
    truncated: bool = False,
    require_think_close: bool = True,
) -> bool:
    """Strict math answer verifier:
    1. Rejects any truncated generation (`truncated=True`) so unfinished CoTs never score false positives.
    2. Rejects unclosed `<think>` responses when `require_think_close=True` (or whenever `<think>` appears without `</think>`).
    3. Extracts answers EXCLUSIVELY from `tail` strictly after `</think>` — never reaches back inside `<think>` scratchpad.
    """
    if truncated:
        return False
    if "</think>" in response:
        tail = response.rsplit("</think>", 1)[-1]
    elif require_think_close or "<think>" in response:
        return False
    else:
        tail = response

    if not tail.strip():
        return False

    boxed = extract_last_boxed(tail)
    gold_str = str(gold_answer).strip()

    if boxed is not None and _normalize_simple(boxed) == _normalize_simple(gold_str):
        return True

    try:
        from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

        extraction = (LatexExtractionConfig(), ExprExtractionConfig())
        gold_parsed = parse(f"${gold_str}$", extraction_config=extraction)
        # If explicit \boxed{} is present in tail, grade ONLY that boxed expression; otherwise parse tail after </think>
        candidates = [f"\\boxed{{{boxed}}}"] if boxed is not None else [tail]
        for cand in candidates:
            pred_parsed = parse(cand, extraction_config=extraction)
            if gold_parsed and pred_parsed and verify(gold_parsed, pred_parsed):
                return True
    except Exception:
        pass

    if boxed is not None:
        return _normalize_simple(boxed) == _normalize_simple(gold_str)

    # Fallback for GSM8K '#### 42' format strictly inside post-</think> tail
    m = re.search(r"####\s*([-+]?\d[\d,./]*)", tail)
    if m:
        return m.group(1).replace(",", "") == gold_str.replace(",", "")
    return False


def majority_vote_correct(q_records: list[dict[str, Any]]) -> bool:
    if not q_records:
        return False
    # Filter out truncated or unclosed-</think> rollouts so unfinished drafts never cast votes
    valid_recs = [
        r for r in q_records
        if (not r.get("truncated", False)) and ("</think>" in str(r.get("response", "")))
    ]
    if not valid_recs:
        return False
    if len(valid_recs) == 1:
        return bool(valid_recs[0]["correct"])

    try:
        from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

        extraction = (LatexExtractionConfig(), ExprExtractionConfig())
        clusters: list[list[Any]] = []
        for r in valid_recs:
            tail = str(r["response"]).rsplit("</think>", 1)[-1]
            boxed = extract_last_boxed(tail)
            cand = f"\\boxed{{{boxed}}}" if boxed is not None else tail[-400:]
            pred = parse(cand, extraction_config=extraction)
            if not pred:
                continue
            matched = False
            for cl in clusters:
                try:
                    if verify(cl[0], pred):
                        cl[1] += 1
                        matched = True
                        break
                except Exception:
                    pass
            if not matched:
                clusters.append([pred, 1, bool(r["correct"])])
        if clusters:
            clusters.sort(key=lambda c: c[1], reverse=True)
            return bool(clusters[0][2])
    except Exception:
        pass

    boxed_pairs = [
        (extract_last_boxed(str(r["response"]).rsplit("</think>", 1)[-1]), bool(r["correct"]))
        for r in valid_recs
    ]
    valid = [(_normalize_simple(b), c) for b, c in boxed_pairs if b is not None]
    if not valid:
        return False
    top_ans = Counter(b for b, _ in valid).most_common(1)[0][0]
    for b, c in valid:
        if b == top_ans:
            return c
    return False


def exact_mcnemar_p(b_wins: int, a_wins: int) -> float:
    """Exact two-sided binomial McNemar test on discordant pairs (b_wins vs a_wins)."""
    n_disc = b_wins + a_wins
    if n_disc == 0:
        return 1.0
    k = min(b_wins, a_wins)
    # Sum_{i=0..k} C(n_disc, i) * 0.5^n_disc in log-space / exact integers to prevent overflow
    log_denom = n_disc * math.log(2.0)
    tail_prob = 0.0
    for i in range(k + 1):
        log_c = math.lgamma(n_disc + 1) - math.lgamma(i + 1) - math.lgamma(n_disc - i + 1)
        tail_prob += math.exp(log_c - log_denom)
    return min(1.0, 2.0 * tail_prob)


def paired_bootstrap_ci(
    scores_a: list[float],
    scores_b: list[float],
    seed: int = 42,
    n_boot: int = 10000,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI with Phipson-Smyth (b+1)/(B+1) Monte Carlo p-value + exact McNemar p-value when binary."""
    assert len(scores_a) == len(scores_b) and len(scores_a) > 0
    deltas = torch.tensor([b - a for a, b in zip(scores_a, scores_b)], dtype=torch.float32)
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randint(len(deltas), (n_boot, len(deltas)), generator=gen)
    boot_means = deltas[idx].mean(dim=1)
    ci_low, ci_high = boot_means.quantile(torch.tensor([0.025, 0.975])).tolist()

    # Phipson & Smyth (2010) Monte Carlo exact p-value: never reports impossible 0.0
    cnt_le = int((boot_means <= 0).sum().item())
    cnt_ge = int((boot_means >= 0).sum().item())
    p_two_sided = min(1.0, 2.0 * float(min(cnt_le, cnt_ge) + 1) / float(n_boot + 1))

    is_binary = all(x in (0.0, 1.0) for x in scores_a) and all(x in (0.0, 1.0) for x in scores_b)
    b_only = sum(1 for a, b in zip(scores_a, scores_b) if a == 0.0 and b == 1.0) if is_binary else None
    a_only = sum(1 for a, b in zip(scores_a, scores_b) if a == 1.0 and b == 0.0) if is_binary else None
    p_mcnemar = exact_mcnemar_p(b_only, a_only) if (b_only is not None and a_only is not None) else None

    return {
        "n": len(deltas),
        "n_boot": n_boot,
        "mean_a": float(sum(scores_a) / len(scores_a)),
        "mean_b": float(sum(scores_b) / len(scores_b)),
        "delta_b_minus_a": float(deltas.mean().item()),
        "ci95": [float(ci_low), float(ci_high)],
        "p_boot": float(p_two_sided),
        "p_mcnemar": float(p_mcnemar) if p_mcnemar is not None else None,
        "b_only_wins": b_only,
        "a_only_wins": a_only,
    }


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
