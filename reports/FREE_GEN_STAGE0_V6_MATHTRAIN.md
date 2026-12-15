# Zero-Leakage 4-Condition Stage-0 Free-Generation Causal Report (`V6_MATHTRAIN`)

- **Probes**: `95` multi-step `MATH-lighteval` train-split problems (`0%` evaluation-benchmark overlap; **full-prefix regex + symbolic `math_verify` leakage audit = `0 / 95` leaked**; all raw completions saved to `free_gen_stage0_v5_graded.jsonl`).
- **Exact Matched Prefix Lengths (chars / blocks)**: `full` = `2948.3` (`23.08` blks) | `loopdiff (Δ1−Δ4)` = `2475.2` (`17.61` blks) | `shallow_r1 (Δ1)` = `2439.5` (`18.35` blks) | `uniform` = `2391.4` (`19.85` blks).
- **Mean Loop Absorption Differential (`Δ1 − Δ4`) of Dropped Blocks**: `loopdiff` = **`+0.1560`** vs `shallow_r1` = `-0.0792`.

## 1. Accuracy (%) by Model × Loop Depth (`T`) × Prefix Condition

| Model | `T` | `full` | `loopdiff (Δ1−Δ4)` | `shallow_r1 (Δ1)` | `uniform` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Ouro-1.4B` | 1 | 40.00% | **29.47%** | 40.00% | 44.21% |
| `Ouro-1.4B` | 2 | 70.53% | **62.11%** | 63.16% | 70.53% |
| `Ouro-1.4B` | 3 | 75.79% | **77.89%** | 69.47% | 72.63% |
| `Ouro-1.4B` | 4 | 71.58% | **69.47%** | 73.68% | 77.89% |
| `Ouro-2.6B` | 1 | 42.11% | **33.68%** | 43.16% | 44.21% |
| `Ouro-2.6B` | 2 | 72.63% | **68.42%** | 67.37% | 71.58% |
| `Ouro-2.6B` | 4 | 76.84% | **71.58%** | 75.79% | 80.00% |

## 2. Paired Statistical Tests (`B=10,000` Phipson-Smyth Bootstrap + Exact McNemar)

| Hypothesis Test | Mean A | Mean B | Δ (B - A) | 95% CI | `p_boot` | `p_McNemar` (+B/-A) |
| :--- | ---: | ---: | ---: | :--- | ---: | :--- |
| Ouro-1.4B T1->T4 within `full` | 40.00% | **71.58%** | **+31.58 pp** | `[+20.00, +42.11] pp` | `0.0002` | `0.0000` (+34/-4) |
| Ouro-1.4B T1->T4 within `loopdiff` | 29.47% | **69.47%** | **+40.00 pp** | `[+28.42, +51.58] pp` | `0.0002` | `0.0000` (+41/-3) |
| Ouro-1.4B DiD Interaction `[(T4-T1)_loopdiff - (T4-T1)_full]` | 31.58% | **40.00%** | **+8.42 pp** | `[-4.21, +21.05] pp` | `0.2164` | n/a (DiD) |
| Ouro-1.4B T1->T4 within `shallow_r1` | 40.00% | **73.68%** | **+33.68 pp** | `[+23.16, +45.26] pp` | `0.0002` | `0.0000` (+36/-4) |
| Ouro-1.4B DiD Interaction `[(T4-T1)_shallow_r1 - (T4-T1)_full]` | 31.58% | **33.68%** | **+2.11 pp** | `[-9.47, +13.68] pp` | `0.7709` | n/a (DiD) |
| Ouro-1.4B T1->T4 within `uniform` | 44.21% | **77.89%** | **+33.68 pp** | `[+23.16, +45.26] pp` | `0.0002` | `0.0000` (+36/-4) |
| Ouro-1.4B DiD Interaction `[(T4-T1)_uniform - (T4-T1)_full]` | 31.58% | **33.68%** | **+2.11 pp** | `[-7.37, +12.63] pp` | `0.7487` | n/a (DiD) |
| Ouro-1.4B T2->T4 within `full` | 70.53% | **71.58%** | **+1.05 pp** | `[-7.37, +9.47] pp` | `0.9153` | `1.0000` (+9/-8) |
| Ouro-1.4B T2->T4 within `loopdiff` | 62.11% | **69.47%** | **+7.37 pp** | `[-3.16, +17.89] pp` | `0.1964` | `0.2295` (+16/-9) |
| Ouro-1.4B DiD Interaction `[(T4-T2)_loopdiff - (T4-T2)_full]` | 1.05% | **7.37%** | **+6.32 pp** | `[-7.37, +20.00] pp` | `0.4070` | n/a (DiD) |
| Ouro-1.4B T2->T4 within `shallow_r1` | 63.16% | **73.68%** | **+10.53 pp** | `[+3.16, +18.95] pp` | `0.0098` | `0.0213` (+13/-3) |
| Ouro-1.4B DiD Interaction `[(T4-T2)_shallow_r1 - (T4-T2)_full]` | 1.05% | **10.53%** | **+9.47 pp** | `[-3.16, +23.16] pp` | `0.1774` | n/a (DiD) |
| Ouro-1.4B T2->T4 within `uniform` | 70.53% | **77.89%** | **+7.37 pp** | `[+0.00, +15.79] pp` | `0.0784` | `0.1185` (+11/-4) |
| Ouro-1.4B DiD Interaction `[(T4-T2)_uniform - (T4-T2)_full]` | 1.05% | **7.37%** | **+6.32 pp** | `[-5.29, +18.95] pp` | `0.3520` | n/a (DiD) |
| Ouro-1.4B T=4 Direct Selection: `deep_r4 (loopdiff)` vs `shallow_r1` (matched chars) | 73.68% | **69.47%** | **-4.21 pp** | `[-13.68, +4.21] pp` | `0.4096` | `0.4807` (+7/-11) |
| Ouro-1.4B T=4 Direct Selection: `deep_r4 (loopdiff)` vs `uniform` (matched chars) | 77.89% | **69.47%** | **-8.42 pp** | `[-16.84, +0.00] pp` | `0.0550` | `0.0768` (+4/-12) |
| Ouro-2.6B T1->T4 within `full` | 42.11% | **76.84%** | **+34.74 pp** | `[+24.21, +45.26] pp` | `0.0002` | `0.0000` (+36/-3) |
| Ouro-2.6B T1->T4 within `loopdiff` | 33.68% | **71.58%** | **+37.89 pp** | `[+27.37, +48.42] pp` | `0.0002` | `0.0000` (+38/-2) |
| Ouro-2.6B DiD Interaction `[(T4-T1)_loopdiff - (T4-T1)_full]` | 34.74% | **37.89%** | **+3.16 pp** | `[-9.47, +15.79] pp` | `0.6675` | n/a (DiD) |
| Ouro-2.6B T1->T4 within `shallow_r1` | 43.16% | **75.79%** | **+32.63 pp** | `[+23.13, +43.16] pp` | `0.0002` | `0.0000` (+33/-2) |
| Ouro-2.6B DiD Interaction `[(T4-T1)_shallow_r1 - (T4-T1)_full]` | 34.74% | **32.63%** | **-2.11 pp** | `[-14.74, +10.53] pp` | `0.7967` | n/a (DiD) |
| Ouro-2.6B T1->T4 within `uniform` | 44.21% | **80.00%** | **+35.79 pp** | `[+25.26, +46.32] pp` | `0.0002` | `0.0000` (+37/-3) |
| Ouro-2.6B DiD Interaction `[(T4-T1)_uniform - (T4-T1)_full]` | 34.74% | **35.79%** | **+1.05 pp** | `[-11.58, +13.68] pp` | `0.9389` | n/a (DiD) |
| Ouro-2.6B T2->T4 within `full` | 72.63% | **76.84%** | **+4.21 pp** | `[-3.16, +11.58] pp` | `0.3320` | `0.4240` (+9/-5) |
| Ouro-2.6B T2->T4 within `loopdiff` | 68.42% | **71.58%** | **+3.16 pp** | `[-6.32, +13.68] pp` | `0.5949` | `0.6776` (+13/-10) |
| Ouro-2.6B DiD Interaction `[(T4-T2)_loopdiff - (T4-T2)_full]` | 4.21% | **3.16%** | **-1.05 pp** | `[-15.79, +12.63] pp` | `0.9517` | n/a (DiD) |
| Ouro-2.6B T2->T4 within `shallow_r1` | 67.37% | **75.79%** | **+8.42 pp** | `[-1.05, +17.89] pp` | `0.0914` | `0.1153` (+14/-6) |
| Ouro-2.6B DiD Interaction `[(T4-T2)_shallow_r1 - (T4-T2)_full]` | 4.21% | **8.42%** | **+4.21 pp** | `[-7.37, +14.74] pp` | `0.5447` | n/a (DiD) |
| Ouro-2.6B T2->T4 within `uniform` | 71.58% | **80.00%** | **+8.42 pp** | `[+2.11, +15.79] pp` | `0.0206` | `0.0386` (+10/-2) |
| Ouro-2.6B DiD Interaction `[(T4-T2)_uniform - (T4-T2)_full]` | 4.21% | **8.42%** | **+4.21 pp** | `[-6.32, +14.74] pp` | `0.4956` | n/a (DiD) |
| Ouro-2.6B T=4 Direct Selection: `deep_r4 (loopdiff)` vs `shallow_r1` (matched chars) | 75.79% | **71.58%** | **-4.21 pp** | `[-12.63, +4.21] pp` | `0.3898` | `0.4545` (+6/-10) |
| Ouro-2.6B T=4 Direct Selection: `deep_r4 (loopdiff)` vs `uniform` (matched chars) | 80.00% | **71.58%** | **-8.42 pp** | `[-17.89, +1.05] pp` | `0.0892` | `0.1153` (+6/-14) |
