## Arm b10 (batch 10, 5630 steps, 1126 per task, 10 seeds)

| Method | Final accuracy | Forgetting | Accuracy at end of own task | Task 0 final | Task 1 final | Task 2 final | Task 3 final | Task 4 final |
|---|---|---|---|---|---|---|---|---|
| Finetune | 13.9 ± 1.5 | 87.2 ± 4.0 | 83.6 ± 4.6 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 69.2 ± 7.7 |
| ER | 57.9 ± 1.1 | 49.9 ± 1.3 | 97.8 ± 0.1 | 64.2 ± 2.4 | 40.1 ± 2.4 | 37.3 ± 2.2 | 53.3 ± 2.5 | 94.5 ± 0.6 |
| PDCL_RS | 60.4 ± 1.9 | 45.8 ± 2.4 | 97.1 ± 0.3 | 61.9 ± 4.1 | 51.1 ± 2.6 | 38.2 ± 2.5 | 57.7 ± 3.4 | 93.2 ± 0.9 |

| Paired difference | Final accuracy | 2 SE | Reading | Forgetting |
|---|---|---|---|---|
| ER − Finetune | +44.0 ± 1.8 | 3.5 | real, positive | -37.3 ± 4.8 |
| PDCL_RS − Finetune | +46.6 ± 3.0 | 6.1 | real, positive | -41.3 ± 3.1 |
| PDCL_RS − ER | +2.6 ± 2.3 | 4.5 | null | -4.1 ± 2.9 |

| Task k | λ_k mean after its phase | λ_k max | λ_k last | stored-example loss (PDCL_RS) | share of checkpoints above ε | replayed-batch loss (PDCL_RS) | test loss (PDCL_RS) | stored examples at the end (PDCL_RS) | stored-example loss (ER) | share above ε (ER) | test loss (ER) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 4.04 ± 0.86 | 4.90 ± 1.13 | 4.16 ± 1.19 | 0.0107 ± 0.0032 | 0.16 ± 0.05 | 0.0142 ± 0.0026 | 2.58 ± 0.40 | 19.7 ± 1.4 | 0.0269 ± 0.0097 | 0.24 ± 0.09 | 1.91 ± 0.22 |
| 1 | 9.60 ± 1.40 | 10.25 ± 1.52 | 9.87 ± 1.48 | 0.0273 ± 0.0056 | 0.24 ± 0.03 | 0.0342 ± 0.0044 | 5.16 ± 0.48 | 28.1 ± 1.7 | 0.1081 ± 0.0402 | 0.59 ± 0.08 | 5.96 ± 0.62 |
| 2 | 8.49 ± 1.09 | 9.62 ± 1.24 | 9.39 ± 1.25 | 0.0425 ± 0.0075 | 0.34 ± 0.06 | 0.0467 ± 0.0055 | 4.59 ± 0.34 | 25.8 ± 1.3 | 0.1991 ± 0.0521 | 0.82 ± 0.08 | 5.45 ± 0.82 |
| 3 | 7.13 ± 0.80 | 7.50 ± 0.85 | 7.34 ± 0.86 | 0.0291 ± 0.0068 | 0.47 ± 0.10 | 0.0702 ± 0.0076 | 3.58 ± 0.50 | 26.4 ± 0.2 | 0.2197 ± 0.0797 | 0.89 ± 0.05 | 5.12 ± 0.95 |

Fine-tuning 13.9, ER 57.9 (paper: ER Reservoir 48.8, ER Ring 46.2), PDCL_RS 60.4 (paper: PDCL 57.8, PDCL0 52.8). Mean λ after a task's phase 7.31; share of checkpoints with stored-example loss above ε 0.30.

- FAIL: (i) fine-tuning between 15 and 25
- PASS: (ii) ER more than 20 points above fine-tuning
- PASS: (iii) PDCL_RS not more than 2 SE below ER
- FAIL: (iv-a) ER within 5 of 48.8
- PASS: (iv-b) PDCL_RS within 5 of 57.8
- PASS: PDCL_RS more than 5 points and 2 SE above fine-tuning
- PASS: not: duals near zero (< 0.01) while constraints violated

**Verdict by the registered criteria, arm b10: OUTSIDE THE REGISTERED CASES (PDCL_RS well above fine-tuning, but (i) or (ii) fails)**

## Arm b64 (batch 64, 875 steps, 175 per task, 10 seeds)

| Method | Final accuracy | Forgetting | Accuracy at end of own task | Task 0 final | Task 1 final | Task 2 final | Task 3 final | Task 4 final |
|---|---|---|---|---|---|---|---|---|
| Finetune | 11.8 ± 1.2 | 92.4 ± 1.9 | 85.8 ± 1.8 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 59.1 ± 6.2 |
| ER | 58.3 ± 1.7 | 48.5 ± 1.1 | 97.1 ± 1.0 | 63.4 ± 1.7 | 45.6 ± 2.1 | 34.4 ± 2.0 | 56.6 ± 2.6 | 91.6 ± 3.7 |
| PDCL_RS | 58.2 ± 1.4 | 44.9 ± 2.3 | 94.1 ± 1.1 | 66.8 ± 1.6 | 44.3 ± 2.7 | 37.0 ± 2.1 | 57.0 ± 2.8 | 85.8 ± 2.8 |

| Paired difference | Final accuracy | 2 SE | Reading | Forgetting |
|---|---|---|---|---|
| ER − Finetune | +46.5 ± 2.2 | 4.4 | real, positive | -44.0 ± 2.5 |
| PDCL_RS − Finetune | +46.4 ± 1.4 | 2.9 | real, positive | -47.5 ± 2.8 |
| PDCL_RS − ER | -0.1 ± 2.4 | 4.9 | null | -3.6 ± 2.3 |

| Task k | λ_k mean after its phase | λ_k max | λ_k last | stored-example loss (PDCL_RS) | share of checkpoints above ε | replayed-batch loss (PDCL_RS) | test loss (PDCL_RS) | stored examples at the end (PDCL_RS) | stored-example loss (ER) | share above ε (ER) | test loss (ER) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2.82 ± 0.21 | 3.11 ± 0.25 | 3.06 ± 0.25 | 0.0117 ± 0.0025 | 0.26 ± 0.04 | 0.0488 ± 0.0036 | 1.14 ± 0.07 | 22.4 ± 0.5 | 0.0213 ± 0.0051 | 0.39 ± 0.06 | 1.19 ± 0.10 |
| 1 | 3.30 ± 0.25 | 3.82 ± 0.30 | 3.80 ± 0.31 | 0.0306 ± 0.0041 | 0.50 ± 0.06 | 0.0775 ± 0.0058 | 3.18 ± 0.25 | 24.5 ± 0.7 | 0.0697 ± 0.0266 | 0.56 ± 0.06 | 3.25 ± 0.14 |
| 2 | 4.26 ± 0.41 | 5.42 ± 0.62 | 5.41 ± 0.63 | 0.1035 ± 0.0196 | 0.82 ± 0.08 | 0.1598 ± 0.0180 | 3.35 ± 0.34 | 26.5 ± 0.9 | 0.1550 ± 0.0555 | 0.78 ± 0.06 | 3.99 ± 0.43 |
| 3 | 3.25 ± 0.29 | 4.30 ± 0.46 | 4.29 ± 0.47 | 0.1502 ± 0.0307 | 0.82 ± 0.09 | 0.2505 ± 0.0268 | 2.20 ± 0.23 | 26.6 ± 0.2 | 0.1532 ± 0.0532 | 0.88 ± 0.03 | 2.29 ± 0.15 |

Fine-tuning 11.8, ER 58.3 (paper: ER Reservoir 48.8, ER Ring 46.2), PDCL_RS 58.2 (paper: PDCL 57.8, PDCL0 52.8). Mean λ after a task's phase 3.41; share of checkpoints with stored-example loss above ε 0.60.

- FAIL: (i) fine-tuning between 15 and 25
- PASS: (ii) ER more than 20 points above fine-tuning
- PASS: (iii) PDCL_RS not more than 2 SE below ER
- FAIL: (iv-a) ER within 5 of 48.8
- PASS: (iv-b) PDCL_RS within 5 of 57.8
- PASS: PDCL_RS more than 5 points and 2 SE above fine-tuning
- PASS: not: duals near zero (< 0.01) while constraints violated

**Verdict by the registered criteria, arm b64: OUTSIDE THE REGISTERED CASES (PDCL_RS well above fine-tuning, but (i) or (ii) fails)**

