# A7: metadata and the streams `seed` and `family`

Written by `python -m domainbed.scripts.a7_analysis` from the dataset and `domainbed/streams.py`; no runs.

## M1. Metadata columns

| Column | Distinct values | What it is |
|---|---|---|
| env | 4 | the design round (env0 to env3) |
| target | 2 | antigen target label: SARS_CoV_2 8821, HIV1 1785 |
| ag | 172 | antigen sequence |
| pdb | 175 | structure the complex was taken from |
| fv_heavy_aho_seed | 747 | heavy chain of the seed antibody |
| fv_light_aho_seed | 485 | light chain of the seed antibody |
| seed_ab | 943 | seed antibody = heavy and light seed chain (derived) |
| family | 122 | antigen family by sequence (derived, see M2) |
| edist | 131 | edit distance of the design to its seed |
| ddG | 9801 | computed binding energy change (the label is its sign) |
| is_more_stable | 2 | equals the label |
| is_binder | 2 | the label |

Other columns: Unnamed: 0, fv_heavy, fv_light, fv_heavy_aho, fv_light_aho, seq_id (sequences and identifiers). **There is no design-method column**, so no `method` stream is built.

Seed antibodies: 943, 1 to 51 examples each (median 9); 940 of them are designed against one antigen only, and every one has a single target label. First design round of a seed antibody: env0 349, env1 497, env2 38, env3 59. First design round of an antigen: env0 85, env1 83, env2 3, env3 1.

## M2. Antigen families

The only family-like column is `target`: HIV1: 1785 examples (16.8%), 19 antigens, binder rate 0.619; SARS_CoV_2: 8821 examples (83.2%), 153 antigens, binder rate 0.505. Two groups of 17% and 83% cannot make four tasks of equal size, and the larger label covers unrelated proteins. The label-free grouping used instead: two antigens are linked when the 4-mers they share are at least 30% of the distinct 4-mers of the shorter one; a family is a connected group of linked antigens (`streams.antigen_families`). This gives **122 families**, 24 of them with more than one antigen; first design round of a family: env0 69, env1 50, env2 2, env3 1. The largest:

| Family (first structures) | Examples | Antigens | Binder rate | First round | HIV-1 label share |
|---|---|---|---|---|---|
| 3jwo, 4j6r, 4jpw, 4lsq | 1492 | 18 | 0.633 | env0 | 0.94 |
| 3p11, 4p59 | 418 | 2 | 0.550 | env0 | 0.00 |
| 3be1, 3n85 | 390 | 2 | 0.810 | env0 | 0.00 |
| 2jel | 320 | 1 | 0.275 | env0 | 0.00 |
| 1eo8, 1qfu, 4kvn, 5w42 | 284 | 4 | 0.356 | env0 | 0.00 |
| 2cmr, 2xra, 5c0r | 275 | 3 | 0.662 | env0 | 0.95 |
| 4ala, 4ffz, 4l5f, 5vic | 265 | 4 | 0.634 | env0 | 0.00 |
| 4uv7 | 225 | 1 | 0.524 | env1 | 0.00 |

How much the families depend on the two constants:

| k | Threshold | Families | With more than one antigen | Largest (examples) | Second largest |
|---|---|---|---|---|---|
| 3 | 0.2 | 87 | 24 | 1903 | 1492 |
| 3 | 0.3 | 119 | 25 | 1492 | 418 |
| 3 | 0.5 | 123 | 24 | 1492 | 418 |
| 4 | 0.2 | 118 | 26 | 1492 | 418 |
| 4 | 0.3 | 122 | 24 | 1492 | 418 |
| 4 | 0.5 | 126 | 26 | 1124 | 418 |
| 5 | 0.2 | 121 | 25 | 1492 | 418 |
| 5 | 0.3 | 124 | 24 | 1487 | 418 |
| 5 | 0.5 | 128 | 28 | 1124 | 418 |

## Stream `seed`

| Task | Examples | Binder rate | Change | Seed antibodies | Antigens | Families | HIV-1 share | Share from env0 / env1 / env2 / env3 |
|---|---|---|---|---|---|---|---|---|
| 0 | 2642 | 0.529 |  | 191 | 45 | 41 | 0.076 | 0.32 / 0.29 / 0.18 / 0.22 |
| 1 | 2670 | 0.546 | +0.018 | 248 | 56 | 40 | 0.326 | 0.17 / 0.38 / 0.17 / 0.27 |
| 2 | 2639 | 0.452 | -0.094 | 218 | 65 | 60 | 0.030 | 0.00 / 0.41 / 0.16 / 0.43 |
| 3 | 2655 | 0.567 | +0.115 | 286 | 79 | 61 | 0.240 | 0.00 / 0.37 / 0.15 / 0.48 |

Swing (highest minus lowest task binder rate): **0.115**. Pattern: alternates (+0.018, -0.094, +0.115). Majority-class accuracy of the tasks: 52.9, 54.6, 54.8, 56.7.

Share of each later task's examples whose group occurs in an earlier task:

| Group | Task 1 | Task 2 | Task 3 |
|---|---|---|---|
| antigen | 0.031 | 0.153 | 0.296 |
| seed antibody (heavy and light seed) | 0.000 | 0.000 | 0.000 |
| antigen family | 0.432 | 0.458 | 0.620 |
| heavy seed chain | 0.000 | 0.082 | 0.032 |
| light seed chain | 0.025 | 0.067 | 0.097 |

## Stream `family`

| Task | Examples | Binder rate | Change | Seed antibodies | Antigens | Families | HIV-1 share | Share from env0 / env1 / env2 / env3 |
|---|---|---|---|---|---|---|---|---|
| 0 | 2642 | 0.584 |  | 284 | 33 | 9 | 0.530 | 0.14 / 0.40 / 0.17 / 0.29 |
| 1 | 2676 | 0.499 | -0.084 | 204 | 45 | 30 | 0.098 | 0.23 / 0.33 / 0.16 / 0.29 |
| 2 | 2641 | 0.484 | -0.015 | 229 | 46 | 37 | 0.047 | 0.12 / 0.35 / 0.18 / 0.34 |
| 3 | 2647 | 0.529 | +0.044 | 226 | 48 | 46 | 0.000 | 0.00 / 0.38 / 0.15 / 0.47 |

Swing (highest minus lowest task binder rate): **0.099**. Pattern: neither (-0.084, -0.015, +0.044). Majority-class accuracy of the tasks: 58.4, 50.1, 51.6, 52.9.

Share of each later task's examples whose group occurs in an earlier task:

| Group | Task 1 | Task 2 | Task 3 |
|---|---|---|---|
| antigen | 0.000 | 0.000 | 0.000 |
| seed antibody (heavy and light seed) | 0.000 | 0.000 | 0.000 |
| antigen family | 0.000 | 0.000 | 0.000 |
| heavy seed chain | 0.000 | 0.000 | 0.000 |
| light seed chain | 0.000 | 0.011 | 0.000 |

## Next to the earlier streams

| Stream | Binder rate of tasks 0 to 3 | Swing | Antigen seen earlier (tasks 1, 2, 3) | Seed antibody seen earlier | Family seen earlier |
|---|---|---|---|---|---|
| `seed` | 0.529, 0.546, 0.452, 0.567 | 0.115 | 0.03, 0.15, 0.30 | 0.00, 0.00, 0.00 | 0.43, 0.46, 0.62 |
| `family` | 0.584, 0.499, 0.484, 0.529 | 0.099 | 0.00, 0.00, 0.00 | 0.00, 0.00, 0.00 | 0.00, 0.00, 0.00 |
| `aglen` | 0.517, 0.507, 0.575, 0.495 | 0.080 | 0.00, 0.00, 0.00 | 0.00, 0.00, 0.00 | 0.00, 0.63, 0.11 |
| `rounds` | 0.488, 0.594, 0.391, 0.526 | 0.203 | 0.49, 0.99, 0.99 | 0.39, 0.95, 0.96 | 0.72, 0.99, 0.99 |
| `active` | 0.536, 0.754, 0.515, 0.290 | 0.464 | 1.00, 1.00, 1.00 | 0.95, 0.94, 0.92 | 1.00, 1.00, 1.00 |
