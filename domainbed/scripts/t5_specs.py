"""T5 sweep specs: task order and a fixed replay budget on the real rounds.

    python -m domainbed.scripts.t5_specs

Writes `results/t5_sweeps.json` (the whole job list) and four disjoint per-GPU
files, split by seed (seeds 0-4 on GPU 0, 5-9 on GPU 1), so two processes never
write the same run directory:

    results/t5_sweeps_gpu{0,1}.json        T5a (whole stream, leave-one-round-out)
                                           and T5b at 3,000 steps
    results/t5_sweeps_gpu{0,1}_long.json   T5b at 15,000 steps (run as a second,
                                           concurrent process on the same GPU, since
                                           its batches are small and long)

The design is registered in `findings/findings.md`, section 0o, and was fixed before any T5
run existed. Ten seeds (0-9); default hyperparameters unless stated.

How an order is imposed. The training order is the hparam `train_order` of
train_batched.py (added for T5): phase d trains on round train_order[d]; the data
stay grouped as in `rounds`, so every round keeps the train/validation split it has
in the paper's runs for a given seed, whatever its position. (A stream
`rounds:<perm>` gives the same sequence of tasks, but keys each task's split by its
position, so the split of a round would change with the order. With `train_order`
the orders differ only in their order, and all orders train in one batch.)

T5a, whole stream (`outputs/t5/whole`): every one of the 24 orders of the four
rounds, `envs: [-1]`, 4,000 steps (1,000 per task), checkpoint every 250 steps,
memory 200. Arms `{Finetune,ER,PDCL_RS}__o<perm>`, e.g. `PDCL_RS__o3120` visits
rounds 3, 1, 2, 0. 24 x 3 x 10 = 720 runs.

T5a, leave-one-round-out (`outputs/t5/loo`): for each held-out round k and each of
the 6 orders of the other three, 3,000 total steps (1,000 per training round),
checkpoint every 100 steps (as the paper and A2), memory default (200). Arms
`{Finetune,ER,PDCL_RS}__o<abc>`, run directory env<k>_seed<s>. 4 x 6 x 3 x 10 =
720 runs. The index order (the paper's) is among them, with `train_order` given
explicitly (equal to the default; checked bit-identical to omitting it for
Finetune in the smoke run).

T5b, budget (`outputs/t5/budget3000`, `outputs/t5/budget15000`): leave-one-round-out
in the paper's order (stream `rounds`, no `train_order`), 3,000 steps (checkpoint
every 100) and 15,000 steps (checkpoint every 500, the repo default), held-out
rounds 0-3. Arms `Finetune`, `ER` (default: 32 current + 32 per earlier round),
`ER__budget` (`batch_size` 16 for the current round, `replay_batch` 8 per earlier
round: 16 + 2 x 8 = 32 examples per step in the final phase). 2 x 3 x 4 x 10 =
240 runs.

Total 1,680 runs.
"""

import itertools
import json
from pathlib import Path

SEED_GROUPS = {0: [0, 1, 2, 3, 4], 1: [5, 6, 7, 8, 9]}
METHODS = ['Finetune', 'ER', 'PDCL_RS']
MEMORY = 200
BUDGET = {'batch_size': 16, 'replay_batch': 8}


def code(order):
    return 'o' + ''.join(str(e) for e in order)


def whole(seeds):
    out = []
    for perm in itertools.permutations(range(4)):
        base = {'seeds': list(seeds), 'envs': [-1], 'steps': 4000, 'checkpoint_freq': 250,
                'stream': 'rounds', 'output_root': 'outputs/t5/whole', 'tag': code(perm)}
        out.append(base | {'algorithms': ['Finetune'], 'hparams': {'train_order': list(perm)}})
        out.append(base | {'algorithms': ['ER', 'PDCL_RS'],
                           'hparams': {'train_order': list(perm), 'buffer_size': MEMORY}})
    return out


def loo(seeds):
    out = []
    for k in range(4):
        others = [e for e in range(4) if e != k]
        for perm in itertools.permutations(others):
            base = {'seeds': list(seeds), 'envs': [k], 'steps': 3000, 'checkpoint_freq': 100,
                    'stream': 'rounds', 'output_root': 'outputs/t5/loo', 'tag': code(perm)}
            out.append(base | {'algorithms': ['Finetune'], 'hparams': {'train_order': list(perm)}})
            out.append(base | {'algorithms': ['ER', 'PDCL_RS'],
                               'hparams': {'train_order': list(perm), 'buffer_size': MEMORY}})
    return out


def budget(seeds, steps):
    freq = 100 if steps == 3000 else 500
    base = {'seeds': list(seeds), 'envs': [0, 1, 2, 3], 'steps': steps, 'checkpoint_freq': freq,
            'stream': 'rounds', 'output_root': f'outputs/t5/budget{steps}'}
    return [base | {'algorithms': ['Finetune', 'ER']},
            base | {'algorithms': ['ER'], 'tag': 'budget', 'hparams': dict(BUDGET)}]


def main():
    root = Path(__file__).resolve().parents[2] / 'results'
    all_seeds = sorted(s for g in SEED_GROUPS.values() for s in g)
    assert all_seeds == list(range(10))
    full = whole(all_seeds) + loo(all_seeds) + budget(all_seeds, 3000) + budget(all_seeds, 15000)
    (root / 't5_sweeps.json').write_text(json.dumps(full, indent=1) + '\n')
    for gpu, seeds in SEED_GROUPS.items():
        main_specs = whole(seeds) + loo(seeds) + budget(seeds, 3000)
        (root / f't5_sweeps_gpu{gpu}.json').write_text(json.dumps(main_specs, indent=1) + '\n')
        (root / f't5_sweeps_gpu{gpu}_long.json').write_text(
            json.dumps(budget(seeds, 15000), indent=1) + '\n')

    def runs(specs):
        return sum(len(s['algorithms']) * len(s['envs']) * len(s['seeds']) for s in specs)
    print(f"whole {runs(whole(all_seeds))}, loo {runs(loo(all_seeds))}, "
          f"budget3000 {runs(budget(all_seeds, 3000))}, budget15000 {runs(budget(all_seeds, 15000))}, "
          f"total {runs(full)}")


if __name__ == '__main__':
    main()
