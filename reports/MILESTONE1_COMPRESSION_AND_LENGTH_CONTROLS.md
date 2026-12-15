# Milestone 1: External Compression, Concise Prompting, and `s1` Budget-Forcing Controls (`strict_math_verify = True`)

## 1. `Ouro-1.4B` (`T=4`, `MATH-500`, `temp=0.0`)

| Method (`Ouro-1.4B, T=4`) | `MATH-500` Acc | Mean Tokens | Trunc Rate | `@1K / @2K / @4K / @8K` | Paired $\Delta$ (`LoopStride-Direct` minus Row) |
|---|---|---|---|---|---|
| `Base Ouro-1.4B-Thinking` | `85.60%` | `4,220.8` | `11.2%` | `27.0 / 52.2 / 70.4 / 82.2%` | `-0.20 pp` ($p=1.000$), **`-25.0%` tokens** |
| `CleanFull 1.4B` (Dense CoT SFT) | `80.20%` | `4,956.7` | `17.0%` | `8.4 / 45.8 / 68.4 / 77.8%` | **`+5.20 pp`** (`[+2.20, +8.20]`, $p=0.0013$), **`-36.1%` tokens** |
| `Pure-SGP 1.4B` (Teacher step-importance + DPO) | `82.40%` | `3,636.4` | `13.8%` | `34.6 / 64.8 / 78.8 / 81.8%` | **`+3.00 pp`** (`[+0.00, +6.00]`, $p=0.0674$), **`-12.9%` tokens** |
| `SGP-CoT 1.4B` (Teacher hybrid compression + DPO) | `83.80%` | `3,284.4` | `11.2%` | `33.8 / 66.8 / 81.0 / 83.6%` | **`+1.60 pp`** (`[-1.00, +4.40]`, $p=0.3020$), **`-3.6%` tokens** |
| `CleanFull 1.4B + Concise Prompt` | `82.40%` | `4,345.4` | `14.6%` | `18.4 / 53.6 / 72.2 / 80.4%` | **`+3.00 pp`** (`[+0.00, +6.00]`, $p=0.0674$), **`-27.1%` tokens** |
| `Base 1.4B + Budget-Force @2048` (`s1` style) | `73.20%` | `1,521.4` | `20.8%` | `27.0 / 73.2 / — / —` | **`+12.20 pp`** (`[+8.80, +16.00]`, $p<10^{-5}$) |
| `CleanFull 1.4B + Budget-Force @2048` (`s1` style) | `78.40%` | `1,723.5` | `16.6%` | `7.4 / 78.4 / — / —` | **`+7.00 pp`** (`[+4.00, +10.00]`, $p=10^{-5}$) |
| `Base 1.4B + Concise Prompt` (untrained reference) | `88.20%` | `3,422.9` | `8.6%` | `38.8 / 62.4 / 78.2 / 84.0%` | `LoopStride-Direct` (default prompt) wins `@2K (+4.8 pp)`, `@4K (+2.0 pp)`, `@8K (+0.6 pp)` with `-7.5%` fewer tokens |
| **`LoopStride-Direct 1.4B` (Default Prompt)** | **`85.40%`** | **`3,165.9`** | **`9.6%`** | **`35.8 / 67.2 / 80.2 / 84.6%`** | — |

## 2. `Ouro-2.6B` Strict Matched Stage-1 SFT (`2,428` identical prompts, `T=4`, `MATH-500`, `temp=0.0`)

| Method (`Ouro-2.6B, T=4`) | `MATH-500` Acc | Mean Tokens | Trunc Rate | `@1K / @2K / @4K / @8K` | Paired $\Delta$ (`LoopStride 2.6B` minus Row) |
|---|---|---|---|---|---|
| `Base Ouro-2.6B-Thinking` | `89.80%` | `3,899.5` | `6.8%` | `26.2 / 49.8 / 70.4 / 83.4%` | Wins `@2K (+10.4 pp)`, `@4K (+9.0 pp)`, `@8K (+2.0 pp)`, `-11.1%` tokens |
| `CleanFull-Matched 2.6B` (Dense CoT SFT) | `85.00%` | `4,287.1` | `13.2%` | `16.6 / 49.4 / 74.0 / 82.4%` | **`+1.20 pp`** (`MATH`), **`+1.82 pp`** (`GSM8K`, $p=0.0063$), **`-19.1%` tokens** |
| `CleanFull-Matched 2.6B + Concise Prompt` | `86.60%` | `3,759.0` | `11.4%` | `29.2 / 58.6 / 76.8 / 84.8%` | `-0.40 pp` ($p=0.875$ tie), **`LoopStride` (default prompt) uses `-7.8%` fewer tokens & wins `@2K (+1.6 pp) / @4K (+2.6 pp)`** |
| `CleanFull-Matched 2.6B + Budget-Force @2048` | `68.20%` | `1,651.9` | `29.6%` | `14.0 / 68.2 / — / —` | **`+18.00 pp`** (`[+14.20, +22.00]`, $p<10^{-5}$) |
| `CleanFull-Matched 2.6B + Budget-Force @4096` | `82.00%` | `2,340.1` | `13.0%` | `17.2 / 49.2 / 82.0 / —` | **`+4.20 pp`** (`[+1.20, +7.40]`, $p=0.0125$) |
| `Base 2.6B + Concise Prompt` (untrained reference) | `90.40%` | `3,193.9` | `6.6%` | `43.0 / 65.0 / 78.2 / 86.0%` | `LoopStride 2.6B` (default prompt, Stage-1 SFT only) still beats `Base+Concise` at `@4K` (`79.4% vs 78.2%`) |
| **`LoopStride-Matched 2.6B` (Stage-1 SFT, Default Prompt)** | **`86.20%`** | **`3,467.6`** | **`9.8%`** | **`22.4 / 60.2 / 79.4 / 85.4%`** | — |
