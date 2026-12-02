# LoopStride: Aligning Explicit Reasoning Step-Size with Implicit Recurrent Depth in Looped Language Models

Complete research codebase, evaluation benchmarks, vLLM Ouro custom model patch, experiment summaries, and H4 (H200) migration guide for **LoopStride** (targeting **ACL / ICML**).

---

## 1. Motivation & Core Method

Pretrained fixed-depth Looped Language Models (`ByteDance/Ouro-1.4B-Thinking` and `ByteDance/Ouro-2.6B-Thinking`, executing $T=4$ shared-parameter recurrent passes per generated token with static graph inference `early_exit_threshold=1.0`) suffer from two coupled bottlenecks when supervised on verbose single-pass ($T=1$) Chain-of-Thought (CoT) traces:
1. **Low Marginal Depth Utilization**: Over 80% of verbose tokens exhibit $<0.05$ NLL improvement from loop $r=2$ to $r=4$.
2. **Generation Budget Truncation**: Verbose step-by-step arithmetic exhausts token budgets (e.g., `19.8%` truncation on MATH-500 at 6,144 tokens; `~80%` on AIME24/25).

**LoopStride** aligns explicit CoT step-size with latent recurrent depth:
- **Stage 0 Zero-Leakage Causal Probe (`src/loopstride/free_gen_stage0.py`)**: Full-prefix symbolic/regex decontaminated multi-step MATH-500 prefixes comparing `Full`, `Uniform`, `Shallow-r1 (Δ1)`, and **`LoopDiff (Δ4 ≤ τ, max Δ1 − Δ4 + cumulative gap verification)`** under autonomous greedy decoding across $T \in \{1,2,3,4\}$.
- **Counterfactual Depth-Aware / Loop-Differential Compiler (`src/loopstride/stride_compiler_v2.py`)**: Folds local micro-derivations absorbable within $T=4$ loops (`Δ4 <= τ`, prioritized by loop absorption advantage `Δ1 − Δ4` with multi-block cumulative gap re-verification) while protecting milestone steps.
- **Multi-Loop SFT & Decoupled Length-Normalized Loop-DPO (`src/loopstride/train_sft.py`, `src/loopstride/train_v3_dpo.py`)**:
  - Multi-loop cross-entropy supervision on $y^+$;
  - Memory-decoupled length-normalized DPO (`--no-trunc-rejected`, $<16$ GB VRAM per GPU);
  - Cross-loop monotonic progress loss $\mathcal{L}_{\text{prog}}$ on mathematical payload tokens (`prog_char_spans`, with `.detach()` on shallower loops);
  - Output-distribution consistency regularization $\mathcal{L}_{\text{anchor}}$ across loops ($r=2 \to 4$ on prose transitions and $r=4 \to 5$ on 20% $T=5$ unrolls via `set_ouro_ut_steps(model, 5)`).
- **Strict Post-`</think>` Verifier & Statistical Suite (`src/loopstride/grading.py`, `scripts/regrade_all.py`)**:
  - `truncated=True` $\to$ `False`; unclosed `</think>` $\to$ `False`; extracts answers strictly after the final `</think>` via `math_verify`;
  - Reports `B=10,000` Phipson-Smyth Monte Carlo paired bootstrap 95% CIs + exact two-sided binomial McNemar $p$-values.

---

## 2. Repository Structure

```text
loopstride/
├── src/loopstride/
│   ├── ouro_utils.py           # Multi-loop forward, set_ouro_ut_steps (config + instance), chunked NLL/KL, single-<think> alignment
│   ├── free_gen_stage0.py      # Zero-leakage 4-condition Stage-0 free-generation probe + DiD interaction tests
│   ├── stride_compiler_v2.py   # Depth-aware & LoopDiff (Δ1−Δ4 + cumulative check) CoT stride compiler
│   ├── data_prep.py            # Benchmark loaders & strict decontamination
│   ├── train_sft.py            # Stage-1 multi-loop SFT & Dense controls (--filter-ids-file for matched IDs)
│   ├── onpolicy_v3.py          # On-policy T=4 shortest-verified rollout & SGP-style preference builders
│   ├── train_v3_dpo.py         # Memory-safe decoupled length-normalized Loop-DPO trainer
│   ├── eval_runner.py          # Unified vLLM & HF evaluator across T=1,2,3,4,6 and token budgets
│   ├── grading.py              # Strict post-</think> math_verify grader, Maj@K, B=10,000 bootstrap & exact McNemar
│   └── post_probe.py           # Span-stratified cross-loop NLL & top-1 drift probe
├── scripts/
│   ├── launch_v5_surgical.py   # Latest v5 confound-free experiment DAG (Stage-0 v5, 2.6B/Dense matched IDs, LoopDiff)
│   ├── prepare_v5_matched_data.py # Exact 4096-token matched-ID intersection & LoopDiff vs SGP-Δ1 compiler
│   ├── regrade_all.py          # Batch strict re-grader & paired CI / McNemar table generator
│   ├── verify_vllm_loops.py    # Physical OuroDecoderLayer call-count verifier for T=2,4,6
│   └── worker_ls.py            # Atomic multi-GPU queue worker
├── data/
│   ├── eval/                   # All 7 evaluation benchmarks INCLUDED (MATH-500, GSM8K, AIME24/25, OlympiadBench, GPQA, BeyondAIME)
│   ├── stage0_v5_probes.jsonl  # 170 verified zero-leakage 4-condition Stage-0 prefixes
│   └── matched_*_ids_4096.json # Exact matched problem ID lists for 2.6B and Qwen3-1.7B controls
├── env/
│   ├── vllm_ouro_patch/        # REQUIRED custom `ouro.py` + `registry.py` to run ByteDance/Ouro in vLLM!
│   ├── nanoopd_requirements_frozen.txt
│   └── ouro_vllm_requirements_frozen.txt
├── reports/                    # Markdown & JSON tables (STRICT_MAIN_TABLES_AND_CI.md, FREE_GEN_STAGE0.md, POST_PROBE_SPAN_REPORT.md)
├── eval_summaries/             # All 119+ per-model per-benchmark `.summary.json` results
├── run_summaries/              # Training summaries (`samples`, `opt_steps`, hyperparameters, loss curves)
└── MIGRATION_H4_GUIDE.md       # Step-by-step zero-to-running setup on H4 (8x H200, CUDA 4-7)
```

---

## 3. Headline Verified Results (Strict Post-`</think>` `math_verify`)

- **`Ouro-2.6B` (`T=4`, Stage-1 SFT)**:
  - `MATH-500`: Base `79.00%` (`2,927` tok) $\to$ Same-Data `CleanFull-2.6B` `80.40%` (`2,895` tok) $\to$ **`LoopStride-2.6B` `87.20%`** (`2,325` tok, `-19.7%` vs CleanFull, **`+6.80 pp`**, `p < 0.001`; `@2048` budget: `46.80% -> 59.40%`, **`+12.60 pp`**).
  - `GSM8K`: `CleanFull` `92.40%` $\to$ **`LoopStride-2.6B` `95.00%`** (`+2.60 pp`, `p = 0.007`).
  - `AIME24 / AIME25`: Base `21.67% / 15.00%` $\to$ `CleanFull` `27.50% / 25.83%` $\to$ **`LoopStride-2.6B` `34.17% (Maj@4=53.3%) / 28.33%`**.
- **`Ouro-1.4B` (`T=4` & `T=6` Extrapolation)**:
  - `MATH-500 (T=4)`: Base `78.60%` (`2,869` tok, `@2K: 47.80%`) $\to$ `CleanFull` `79.80%` / `TokenSkip` `79.80%` / `OverFold` `72.20%` $\to$ **`LoopStride-Direct-1.4B` `84.80%`** (`2,119` tok, `@2K: 67.60%` **`+19.80 pp`**).
  - `MATH-500 (T=6)`: Base collapses `78.60% -> 74.20%` (`-4.40 pp`); pure offline `SGP-style` drops `84.80% -> 80.00%` (`-4.80 pp`); **`LoopStride-Direct-1.4B` holds `83.60%`** (`+9.40 pp` over Base `T=6`).
- **Active `v5` Surgical Suite (`scripts/launch_v5_surgical.py`)**:
  - Closes all external audit confounds: (1) Zero-leakage 4-condition Stage-0 DiD probe (`501-503`); (2) `4096`-token exact matched-ID `2.6B` & `Dense Qwen3-1.7B` SFT controls (`504-506`); (3) Pure offline & shared-on-policy `LoopDiff (Δ1−Δ4)` vs `SGP-Δ1` head-to-head (`507-510`).

See **[MIGRATION_H4_GUIDE.md](MIGRATION_H4_GUIDE.md)** for exact H4 setup, base model downloads, and training data / checkpoint transfer instructions.
