"""T3 sweep specs: is PDCL just weak replay on a long stream?

    python -m domainbed.scripts.t3_specs

Writes `results/t3_sweeps.json` (the whole job list) and the three disjoint
per-GPU files `results/t3_sweeps_gpu{0,5,6}.json`, split by seed group exactly as
T2 did (seeds 0-3, 4-6, 7-9), so the three processes never share a GPU and never
write the same run directory.

The design is registered in `findings/findings.md`, section 0m, and was fixed before any T3
run existed. Streams `seed:random:16` and `seed:random:4` (the control), 1,000
steps per task (so T x 1,000 steps), memory 200 and 1,000, seeds 0-9,
`envs: [-1]` (the whole stream, no held-out task), default hyperparameters
otherwise, as T1 and T2 used them. Arms per T and memory M:

    Finetune                  the stream, no memory (one set of ten runs per T,
                              shared by the two memory columns)
    ER__w{w}_m{M}             replay at the fixed weight w, for w in 0.01, 0.03,
                              0.1, 0.3, 1 and 3
    PDCL_RS__m{M}             PDCL at the default

300 runs: 2 T x (10 Finetune + 2 memories x (6 ER weights + 1 PDCL) x 10 seeds).
"""

import json
from pathlib import Path

TS = [4, 16]
MEMS = [200, 1000]
WEIGHTS = [0.01, 0.03, 0.1, 0.3, 1, 3]
SEED_GROUPS = {0: [0, 1, 2, 3], 5: [4, 5, 6], 6: [7, 8, 9]}
STEPS_PER_TASK = 1000
CHECKPOINT_FREQ = 250


def specs(seeds):
    out = []
    for T in TS:
        base = {'seeds': list(seeds), 'envs': [-1], 'steps': T * STEPS_PER_TASK,
                'checkpoint_freq': CHECKPOINT_FREQ, 'stream': f'seed:random:{T}',
                'output_root': f'outputs/t3/T{T}'}
        out.append(base | {'algorithms': ['Finetune']})
        for M in MEMS:
            for w in WEIGHTS:
                out.append(base | {'algorithms': ['ER'], 'tag': f'w{w:g}_m{M}',
                                   'hparams': {'buffer_size': M, 'replay_weight': w}})
            out.append(base | {'algorithms': ['PDCL_RS'], 'tag': f'm{M}',
                               'hparams': {'buffer_size': M}})
    return out


def main():
    root = Path(__file__).resolve().parents[2] / 'results'
    all_seeds = sorted(s for g in SEED_GROUPS.values() for s in g)
    assert all_seeds == list(range(10)) and len(set(all_seeds)) == 10
    (root / 't3_sweeps.json').write_text(json.dumps(specs(all_seeds), indent=1) + '\n')
    n = 0
    for gpu, seeds in SEED_GROUPS.items():
        s = specs(seeds)
        (root / f't3_sweeps_gpu{gpu}.json').write_text(json.dumps(s, indent=1) + '\n')
        n += sum(len(x['seeds']) for x in s)
        print(f"gpu {gpu}: seeds {seeds}, {len(s)} sweeps, "
              f"{sum(len(x['seeds']) for x in s)} runs")
    print(f"{len(specs(all_seeds))} sweeps, {n} runs in total")


if __name__ == '__main__':
    main()
