# Autonomous Free-Generation Deleted-Steps × Loop-Depth Rescue (Stage 0 Upgrade)

- **Probes**: `168` multi-step MATH-500 problems (retained `33.17` blocks vs deleted-steps `11.07` blocks; **0 gold answer tokens revealed**, greedy free generation to `\boxed{}`).

| Model | Loops (`T`) | Retained Prefix Acc | Deleted-Steps Prefix Acc | Deletion Drop |
| :--- | ---: | ---: | ---: | ---: |
| `Ouro-1.4B` | 1 | 85.12% | **45.83%** | -39.29 pp |
| `Ouro-1.4B` | 2 | 92.26% | **66.07%** | -26.19 pp |
| `Ouro-1.4B` | 3 | 94.05% | **74.4%** | -19.65 pp |
| `Ouro-1.4B` | 4 | 94.05% | **74.4%** | -19.65 pp |
| `Qwen3-1.7B` | 1 | 52.98% | **23.21%** | -29.77 pp |

- **Paired Rescue (`Ouro-1.4B` `T=2 → T=4` on Deleted-Steps)**: `T=2✗ → T=4✓` = **25** vs `T=2✓ → T=4✗` = **11** (net **+14** problems rescued, 95% CI `[1.79, 15.48]%`, `p=0.0130`).