# LoopStride Stage 0 Zero-Training Diagnostic Report (Figure 1 Data)

## 1. Verbose CoT Loop-Starvation & High-Loop Overthinking Audit

| Model | Tokens | r2==r4 Top-1 Agree | Starved (`ΔNLL<0.05`) | r2 Acc | r3 Acc | r4 Acc | r6 Acc | r3✓→r4✗ Flip | r4✓→r6✗ Flip |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Ouro-1.4B-Thinking` | 180897 | **94.93%** | **81.69%** | 88.32% | 89.12% | 89.2% | 88.94% | 0.73% | 1.34% |
| `Ouro-2.6B-Thinking` | 113441 | **96.55%** | **85.27%** | 88.9% | 89.1% | 89.13% | 89.02% | 0.55% | 0.78% |

## 2. Counterfactual k-Step Skipping Phase Diagram (Matched Target RHS Payload Accuracy %)

| Model / Depth | k=0 (Unfolded) | k=1 Step Skipped | k=2 Steps Skipped | k=3 Steps Skipped | k=5 Steps Skipped |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Ouro-1.4B-Thinking (r1)` | 94.63% *(NLL 0.20)* | 83.75% *(NLL 0.58)* | 77.64% *(NLL 0.84)* | 73.45% *(NLL 1.03)* | 68.35% *(NLL 1.25)* |
| `Ouro-1.4B-Thinking (r2)` | 96.09% *(NLL 0.11)* | 88.71% *(NLL 0.41)* | 82.64% *(NLL 0.65)* | 77.03% *(NLL 0.88)* | 71.60% *(NLL 1.13)* |
| `Ouro-1.4B-Thinking (r3)` | 97.05% *(NLL 0.08)* | 89.89% *(NLL 0.35)* | 84.85% *(NLL 0.55)* | 79.07% *(NLL 0.77)* | 72.60% *(NLL 1.02)* |
| `Ouro-1.4B-Thinking (r4)` | 97.33% *(NLL 0.08)* | 90.07% *(NLL 0.33)* | 85.44% *(NLL 0.53)* | 81.38% *(NLL 0.74)* | 74.02% *(NLL 0.99)* |
| `Ouro-2.6B-Thinking (r1)` | 95.40% *(NLL 0.15)* | 86.00% *(NLL 0.45)* | 81.49% *(NLL 0.69)* | 77.15% *(NLL 0.87)* | 69.94% *(NLL 1.08)* |
| `Ouro-2.6B-Thinking (r2)` | 96.62% *(NLL 0.09)* | 90.71% *(NLL 0.32)* | 85.28% *(NLL 0.50)* | 82.02% *(NLL 0.67)* | 76.36% *(NLL 0.90)* |
| `Ouro-2.6B-Thinking (r3)` | 97.44% *(NLL 0.08)* | 91.34% *(NLL 0.27)* | 87.66% *(NLL 0.42)* | 83.51% *(NLL 0.60)* | 76.98% *(NLL 0.84)* |
| `Ouro-2.6B-Thinking (r4)` | 97.50% *(NLL 0.07)* | 92.31% *(NLL 0.26)* | 88.20% *(NLL 0.41)* | 83.66% *(NLL 0.58)* | 77.50% *(NLL 0.81)* |
| `Qwen3-1.7B (r1)` | 82.57% *(NLL 1.26)* | 75.38% *(NLL 1.73)* | 70.70% *(NLL 1.96)* | 68.72% *(NLL 2.01)* | 60.10% *(NLL 2.39)* |
| `Ouro-1.4B-Thinking-T6 (r1)` | 94.34% *(NLL 0.21)* | 85.77% *(NLL 0.54)* | 79.92% *(NLL 0.73)* | 74.62% *(NLL 0.93)* | 70.84% *(NLL 1.09)* |
| `Ouro-1.4B-Thinking-T6 (r2)` | 95.98% *(NLL 0.10)* | 89.53% *(NLL 0.35)* | 85.01% *(NLL 0.53)* | 79.16% *(NLL 0.73)* | 74.99% *(NLL 1.01)* |
| `Ouro-1.4B-Thinking-T6 (r3)` | 97.24% *(NLL 0.08)* | 90.67% *(NLL 0.28)* | 87.76% *(NLL 0.44)* | 81.65% *(NLL 0.62)* | 74.94% *(NLL 0.87)* |
| `Ouro-1.4B-Thinking-T6 (r4)` | 97.35% *(NLL 0.08)* | 90.97% *(NLL 0.26)* | 87.96% *(NLL 0.42)* | 83.21% *(NLL 0.61)* | 76.06% *(NLL 0.84)* |
| `Ouro-1.4B-Thinking-T6 (r5)` | 96.93% *(NLL 0.08)* | 90.59% *(NLL 0.27)* | 88.43% *(NLL 0.42)* | 82.78% *(NLL 0.60)* | 76.52% *(NLL 0.85)* |
| `Ouro-1.4B-Thinking-T6 (r6)` | 96.70% *(NLL 0.09)* | 90.97% *(NLL 0.27)* | 88.64% *(NLL 0.42)* | 83.04% *(NLL 0.59)* | 75.93% *(NLL 0.84)* |

## 3. Concrete Real Math Cases (Loops 3–4 Absorbing Skipped Steps)

### Case 1 (`math_train-4`)
- **Problem**: Sam is hired for a 20-day period. On days that he works, he earns $\$$60. For each day that he does not work, $\$$30 is subtracted from his earnings. At the end of the 20-day period, he received $\$$660. How many days di
- **Target Milestone**: `Divide both sides by -90: $ y = 6 $` (LHS: `Divide both sides by -90: $ y =` | Gold RHS: ` 6 $`)
- **Skipped Intermediate Steps (`k=2`)**: `['Combine like terms: $ 1200 - 90y = 660 $', 'Subtract 1200 from both sides: $ -90y = -540 $']`
  - `r2` prediction: ` \1 $` (acc=0.333, NLL=1.302)
  - `r4` prediction: ` \6 $` (acc=0.667, NLL=0.63)

### Case 2 (`math_train-8`)
- **Problem**: Tim wants to invest some money in a bank which compounds quarterly with an annual interest rate of $7\%$. To the nearest dollar, how much money should he invest if he wants a total of $\$60,\!000$ at the end of $5$ years
- **Target Milestone**: `Solve for $ P $: $ P = \frac{60000}{1.414778} $` (LHS: `Solve for $ P $: $ P =` | Gold RHS: ` \frac{60000}{1.414778} $`)
- **Skipped Intermediate Steps (`k=2`)**: `['Raise to power: $ 1.0175^{20} \\approx 1.414778 $', 'Equation becomes: $ 60000 = P \\cdot 1.414778 $']`
  - `r2` prediction: ` \frac{60000}{(.0858822 \` (acc=0.526, NLL=1.651)
  - `r4` prediction: ` \frac{60000}{(.0877780 $` (acc=0.737, NLL=1.113)

### Case 3 (`math_train-40`)
- **Problem**: Express $\frac{0.\overline{666}}{1.\overline{333}}$ as a common fraction.
- **Target Milestone**: `$ y = 1.\overline{333} $` (LHS: `$ y =` | Gold RHS: ` 1.\overline{333} $`)
- **Skipped Intermediate Steps (`k=2`)**: `['$ 9x = 6 $', '$ x = \\frac{6}{9} = \\frac{2}{3} $']`
  - `r2` prediction: ` 60overline{333} $` (acc=0.818, NLL=0.692)
  - `r4` prediction: ` 6.\overline{333} $` (acc=0.909, NLL=0.253)

### Case 4 (`math_train-40`)
- **Problem**: Express $\frac{0.\overline{666}}{1.\overline{333}}$ as a common fraction.
- **Target Milestone**: `$ 9z = 3 $` (LHS: `$ 9z =` | Gold RHS: ` 3 $`)
- **Skipped Intermediate Steps (`k=2`)**: `['$ 10z = 3.\\overline{333} $', '$ 10z - z = 3.\\overline{333} - 0.\\overline{333} $']`
  - `r2` prediction: ` 3.` (acc=0.667, NLL=1.052)
  - `r4` prediction: ` 3 $` (acc=1.0, NLL=0.171)

### Case 5 (`math_train-0`)
- **Problem**: Let \[f(x) = \left\{
\begin{array}{cl} ax+3, &\text{ if }x>2, \\
x-5 &\text{ if } -2 \le x \le 2, \\
2x-b &\text{ if } x <-2.
\end{array}
\right.\]Find $a+b$ if the piecewise function is continuous (which means that its 
- **Target Milestone**: `$ b = 3 $` (LHS: `$ b =` | Gold RHS: ` 3 $`)
- **Skipped Intermediate Steps (`k=2`)**: `['$ -4 - b = -7 $', '$ -b = -3 $']`
  - `r2` prediction: ` 2 $` (acc=0.667, NLL=1.114)
  - `r4` prediction: ` 3 $` (acc=1.0, NLL=0.648)
