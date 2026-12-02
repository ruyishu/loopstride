# Strict `math_verify` Re-Graded Paired Bootstrap (B=10,000) & Exact McNemar Tests (`119` files)

| Benchmark | N | Budget | Baseline (A) | Candidate (B) | Acc A | Acc B | Δ (B - A) | 95% CI | `p_boot` (Phipson-Smyth) | `p_McNemar` (+B/-A) |
| :--- | ---: | :--- | :--- | :--- | ---: | ---: | ---: | :--- | ---: | :--- |
| `math500` | 500 | Full (6144) | `base_ouro14b_v2_T4` | `loopstride_v3_fixed_14b_T4` | 78.60% | **84.00%** | **+5.40 pp** | `[+2.20, +8.60] pp` | `0.0006` | `0.0013` (+47/-20) |
| `math500` | 500 | Full (6144) | `base_ouro14b_v2_T4` | `loopstride_direct_14b_T4` | 78.60% | **84.80%** | **+6.20 pp** | `[+3.00, +9.40] pp` | `0.0002` | `0.0002` (+50/-19) |
| `math500` | 500 | @2048 | `base_ouro14b_v2_T4` | `loopstride_direct_14b_T4` | 47.80% | **67.60%** | **+19.80 pp** | `[+16.00, +23.80] pp` | `0.0002` | `0.0000` (+110/-11) |
| `math500` | 500 | Full (6144) | `pure_sgpcot_r1_14b_T4` | `loopstride_direct_14b_T4` | 84.80% | **84.80%** | **+0.00 pp** | `[-2.80, +3.00] pp` | `1.0000` | `1.0000` (+27/-27) |
| `math500` | 500 | Full (6144) | `pure_sgpcot_r1_14b_T6` | `loopstride_direct_14b_T6` | 80.00% | **83.60%** | **+3.60 pp** | `[+0.60, +6.60] pp` | `0.0194` | `0.0273` (+39/-21) |
| `math500` | 500 | Full (6144) | `sgpcot_r1_14b_T4` | `loopstride_direct_14b_T4` | 85.40% | **84.80%** | **-0.60 pp** | `[-3.80, +2.60] pp` | `0.7535` | `0.8043` (+31/-34) |
| `math500` | 500 | Full (6144) | `sgpcot_r1_14b_T6` | `loopstride_direct_14b_T6` | 83.80% | **83.60%** | **-0.20 pp** | `[-3.20, +3.00] pp` | `0.9537` | `1.0000` (+31/-32) |
| `math500` | 500 | Full (6144) | `overfold_ouro14b_v2_T4` | `loopstride_direct_14b_T4` | 72.20% | **84.80%** | **+12.60 pp** | `[+8.60, +16.60] pp` | `0.0002` | `0.0000` (+87/-24) |
| `math500` | 500 | Full (6144) | `tokenskip_ouro14b_v2_T4` | `loopstride_direct_14b_T4` | 79.80% | **84.80%** | **+5.00 pp** | `[+2.00, +8.00] pp` | `0.0018` | `0.0013` (+41/-16) |
| `math500` | 500 | Full (6144) | `cleanfull_ouro14b_v2_T4` | `loopstride_direct_14b_T4` | 79.80% | **84.80%** | **+5.00 pp** | `[+1.80, +8.20] pp` | `0.0020` | `0.0031` (+46/-21) |
| `math500` | 500 | Full (6144) | `base_ouro14b_v2_T6` | `loopstride_direct_14b_T6` | 74.20% | **83.60%** | **+9.40 pp** | `[+6.00, +12.80] pp` | `0.0002` | `0.0000` (+62/-15) |
| `math500` | 500 | Full (6144) | `base_ouro26b_v2_T4` | `loopstride_v2_26b_T4` | 79.00% | **87.20%** | **+8.20 pp** | `[+5.20, +11.20] pp` | `0.0002` | `0.0000` (+53/-12) |
| `math500` | 500 | Full (6144) | `cleanfull_ouro26b_v2_T4` | `loopstride_v2_26b_T4` | 80.40% | **87.20%** | **+6.80 pp** | `[+4.00, +9.60] pp` | `0.0002` | `0.0000` (+43/-9) |
| `gpqa_diamond` | 198 | Full (6144) | `gpqa_base_14b_T4` | `gpqa_direct_14b_T4` | 22.73% | **24.75%** | **+2.02 pp** | `[-4.04, +8.08] pp` | `0.5413` | `0.6177` (+20/-16) |