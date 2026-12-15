# LoopStride: Aligning Explicit Reasoning Step-Size with Implicit Recurrent Depth in Looped Language Models

Complete research codebase, evaluation benchmarks, vLLM Ouro custom model patch, experiment summaries, and H4 (H200) migration guide for **LoopStride** (targeting **ACL / ICML**).

---

## 1. Motivation & Core Method

Pretrained fixed-depth Looped Language Models (`ByteDance/Ouro-1.4B-Thinking` and `ByteDance/Ouro-2.6B-Thinking`, executing $T=4$ shared-parameter recurrent passes per generated token with static graph inference `early_exit_threshold=1.0`) suffer from two coupled bottlenecks when supervised on verbose single-pass ($T=1$) Chain-of-Thought (CoT) traces:
1. **Low Marginal Depth Utilization**: Over 80% of verbose tokens exhibit $<0.05$ NLL improvement from loop $r=2$ to $r=4$.
2. **Generation Budget Truncation**: Verbose step-by-step arithmetic exhausts token budgets (e.g., `19.8%` truncation on MATH-500 at 6,144 tokens; `~80%` on AIME24/25).

**LoopStride** aligns explicit CoT step-size with latent recurrent depth:
- **Stage 0 Zero-Leakage Train-Split Causal Probe (`src/loopstride/free_gen_stage0.py`)**: Full-prefix symbolic/regex decontaminated multi-step `MATH-lighteval` train-split prefixes (`0` evaluation-set overlap) comparing `Full`, `Uniform`, `Shallow-r1 (min peak-Δ1)`, and **`Deep-r4 (min peak-Δ4 + cumulative gap verification)`** under autonomous greedy decoding across $T \in \{1,2,3,4\}$.
- **Bottleneck-Aware Counterfactual Stride Compiler (`src/loopstride/stride_compiler_v2.py`)**: Measures peak token-level counterfactual NLL jump ($0.7\text{top-}6 + 0.3\text{mean}$) across loops, folding hesitation fluff and $T=4$-absorbable micro-derivations in ascending $\Delta_4$ order while protecting algebraic milestones.
- **Multi-Loop SFT & Decoupled Length-Normalized Loop-DPO (`src/loopstride/train_sft.py`, `src/loopstride/train_v3_dpo.py`)**:
  - Unified multi-loop cross-entropy supervision ($0.75\,\mathcal{L}_{r=4} + 0.25\,\mathcal{L}_{r=3}$) on $y^+$;
  - Memory-decoupled length-normalized DPO (`--no-trunc-rejected`, $<16$ GB VRAM per GPU);
  - Cross-loop monotonic progress loss $\mathcal{L}_{\text{prog}}$ on mathematical payload tokens (`prog_char_spans`, adjacent loops $r=2\to 3, 3\to 4$ with `.detach()` on shallower loops);
  - Output-distribution consistency regularization $\mathcal{L}_{\text{anchor}}$ strictly masked to `anchor_char_spans` across adjacent loops ($r=2 \to 3, 3 \to 4$, plus $r=4 \to 5$ on $T=5$ unrolls).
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

## 3. Verified Matched-ID Results & `v6` ACL Suite (`scripts/launch_v6_acl.py`)

- **Exact Matched-ID `Ouro-2.6B` (`2,428` identical problem IDs, `T=4`, Stage-1 SFT, `@6144` baseline prior to `v6` `16k` sweep)**:
  - `MATH-500`: `CleanFull-2.6B-Matched` `83.40%` (`2,772` tok, `@2048`: `46.60%`) $\to$ **`LoopStride-2.6B-Matched` `85.20%`** (`2,320` tok, `-16.3%` tokens; **`@2048`: `61.00%` (`+14.40 pp`, $p = 3.3\times 10^{-15}$)**; mutually-completed `both_fin=416` accuracy preserved at `96.88%` vs `97.84%`).
  - `AIME24 / AIME25 (N=4, @6144)`: `CleanFull-2.6B-Matched` `25.00% / 25.00%` $\to$ **`LoopStride-2.6B-Matched` `34.17% (+9.17 pp, p=0.012) / 29.17%`** (`100%` accuracy preserved on all mutually finished problems, plus `6` and `5` newly finished problems).
- **Matched-ID Single-Pass Contrast (`Dense Qwen3-1.7B`, `4,874` identical problem IDs, `T=1`)**:
  - `MATH-500`: `CleanFull-Matched` `75.60%` $\to$ `Stride-Matched` `74.40%` (`-1.20 pp`), with mutually-completed (`both_fin=383`) accuracy dropping **`94.78% -> 89.82%` (`-4.96 pp`)**.
- **Active `v6` ACL Complete Audit-Closing Suite (`scripts/launch_v6_acl.py`)**:
  - Physical `vLLM + HF` layer-execution hook proof across $T \in \{1,2,3,4,6\}$ (`src/loopstride/vllm_hook_probe.py`);
  - Unconstrained `max_new_tokens=16384` deterministic (`temp=0.0`, full `GSM8K-1319` + `MATH-500`) & multi-sample (`N=8` `AIME24/25`, `N=4` `MATH-500`) evaluations;
  - Inference-only baselines (`Concise Prompting` & `s1-style Budget-Forcing @2048/@4096`);
  - Zero-confound **Same-Backbone `Ouro (T=1 vs T=4) × (CleanFull vs Stride)` Pure-CE $2\times 2$** (`1.4B` & `2.6B`) + **3-seed** (`seed=42, 101, 202`) stability (`scripts/audit_acl_tables.py`).

See **[MIGRATION_H4_GUIDE.md](MIGRATION_H4_GUIDE.md)** for exact H4 setup, base model downloads, and training data / checkpoint transfer instructions.
