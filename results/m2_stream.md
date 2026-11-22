# M2: the streams `rehearse:R`

Written by `python -m domainbed.scripts.m2_analysis --stream` from the dataset and `domainbed/streams.py`; no runs. `rehearse:0` equals `seed:random` example for example (asserted), and the designs that change task at a smaller R also change task at a larger R (asserted).

## Summary

| R | Examples per task | Binder rate of tasks 0 to 3 | Swing | Seed antibody occurs in a later task (share of the examples of tasks 0, 1, 2) | Mean of the three | Mean number of tasks a seed antibody appears in |
|---|---|---|---|---|---|---|
| 0 | 2634, 2678, 2639, 2655 | 0.537, 0.507, 0.528, 0.523 | 0.029 | 0.000, 0.000, 0.000 | 0.000 | 1.00 |
| 0.25 | 2648, 2674, 2649, 2635 | 0.529, 0.516, 0.528, 0.523 | 0.013 | 0.940, 0.897, 0.662 | 0.833 | 2.42 |
| 0.5 | 2656, 2694, 2661, 2595 | 0.522, 0.515, 0.534, 0.524 | 0.019 | 0.975, 0.963, 0.832 | 0.923 | 2.99 |
| 0.75 | 2676, 2709, 2586, 2635 | 0.520, 0.520, 0.531, 0.525 | 0.011 | 0.985, 0.976, 0.913 | 0.958 | 3.25 |
| 1 | 2693, 2705, 2599, 2609 | 0.518, 0.526, 0.519, 0.532 | 0.014 | 0.989, 0.976, 0.923 | 0.963 | 3.31 |

## More

| R | Designs whose task differs from `seed:random` (share) | Seed antibodies per task | Seed antibodies that stay in one task (share) | Seed antibody occurs in an earlier task (share of the examples of tasks 1, 2, 3) | Antigen occurs in a later task (share of the examples of tasks 0, 1, 2) |
|---|---|---|---|---|---|
| 0 | 0.000 | 237, 235, 232, 239 | 1.000 | 0.000, 0.000, 0.000 | 0.963, 0.908, 0.769 |
| 0.25 | 0.189 | 571, 574, 558, 578 | 0.179 | 0.633, 0.895, 0.950 | 1.000, 1.000, 0.980 |
| 0.5 | 0.377 | 712, 711, 699, 702 | 0.084 | 0.843, 0.958, 0.994 | 1.000, 1.000, 0.995 |
| 0.75 | 0.562 | 777, 765, 752, 770 | 0.069 | 0.920, 0.976, 0.994 | 1.000, 1.000, 1.000 |
| 1 | 0.753 | 797, 774, 773, 775 | 0.071 | 0.937, 0.979, 0.990 | 1.000, 1.000, 1.000 |
