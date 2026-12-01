"""P2: build the simulated active-learning stream 'active' (findings/findings.md, section 0e).

    CUDA_VISIBLE_DEVICES=6 python -m domainbed.scripts.p2_build_stream

Round 0 is a random quarter of the 10,606 examples (numpy RandomState(0)). For each
later round r = 1, 2: joint ERM (default hyperparameters, seed 0, 1,000 steps per round
chosen so far, i.e. 1,000 * r steps with one batch of 32 per chosen round per step, the
trainer's usual 80% training split of each round) is trained on rounds 0..r-1; every
example of the remaining pool is scored by the model's predicted binder probability and
the top-scored quarter becomes round r. Round 3 is what remains. Labels train the
scoring model; they never group examples directly.

The scoring model is trained with the code of train_batched.py (same network, initial
weights, split, minibatch stream and Adam as its joint ERM), in a loop of its own because
that trainer does not return the weights.

Writes
    domainbed/active_stream.txt   one character per example (its round, 0-3), in the row
                                  order of streams.frame(); read by streams.task_ids
    results/p2_scoring.json       what the two scoring models did (accuracy, AUC, ...)
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from domainbed.scripts import train_batched as tb

DATA_DIR, SEED, STEPS_PER_ROUND, ROUNDS = 'data', 0, 1000, 4
OUT = tb.REPO_ROOT / 'domainbed' / 'active_stream.txt'


def auc(score, positive):
    """Probability that a random binder is scored above a random non-binder."""
    rank = np.empty(len(score))
    order = np.argsort(score, kind='stable')
    rank[order] = np.arange(1, len(score) + 1)
    for v in np.unique(score[positive]):                 # midranks for ties (rare)
        tie = score == v
        if tie.sum() > 1:
            rank[tie] = rank[tie].mean()
    n1, n0 = positive.sum(), (~positive).sum()
    return float((rank[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def scoring_model(tokens, rounds, pool, device):
    """Joint ERM on the given rounds; returns P(binder) on the pool and a record."""
    order = np.concatenate(rounds + [pool])
    sizes = [len(r) for r in rounds] + [len(pool)]
    d = {'tok': tokens['tok'][order], 'y': tokens['y'][order], 'sizes': sizes}
    data = tb.load_data(DATA_DIR, device, 'rounds', d)
    D = len(rounds)
    n_steps = STEPS_PER_ROUND * D
    job = tb.Job('ERM', D, SEED, n_steps, 250, None, 'unused', DATA_DIR, 'active-build', D + 1)
    bs = job.hparams['batch_size']
    init = job.initial_weights(data['input_shape'])
    P = {k: init[k].detach().unsqueeze(0).to(device).requires_grad_() for k in tb.PARAMS}
    opt = tb.Adam(P, torch.tensor([job.hparams['lr']], device=device),
                  torch.tensor([job.hparams['weight_decay']], dtype=torch.float32, device=device))
    gen = torch.Generator(device=device).manual_seed(SEED)
    keys = [tb.split_keys(sizes[e], SEED, e) for e in range(D)]
    in_rows = [torch.as_tensor(k[0], device=device) + int(data['offsets'][e]) for e, k in enumerate(keys)]
    out_rows = np.concatenate([np.array(k[1]) + int(data['offsets'][e]) for e, k in enumerate(keys)])
    for step in range(n_steps):
        rows = torch.cat([r[torch.randint(len(r), (bs,), device=device, generator=gen)] for r in in_rows])
        logits = tb.forward(P, data, rows.unsqueeze(0))[1]
        loss = -(F.log_softmax(logits, dim=2) * data['y'][rows]).sum(2).mean()
        loss.backward()
        opt.step()
    prob = F.softmax(tb.forward_all(P, data)[0].double(), dim=1)[:, 1].cpu().numpy()   # class 1 = binder
    label = data['y'].argmax(1).cpu().numpy().astype(bool)
    start = int(data['offsets'][D])
    p_pool, y_pool = prob[start:], label[start:]
    record = {
        'trained_on_rounds': list(range(D)), 'steps': n_steps, 'train_examples': int(sum(len(r) for r in in_rows)),
        'final_train_loss': float(loss),
        'val_acc_trained_rounds': float(((prob[out_rows] > 0.5) == label[out_rows]).mean()),
        'pool_n': int(len(pool)), 'pool_binder_rate': float(y_pool.mean()),
        'pool_acc': float(((p_pool > 0.5) == y_pool).mean()),
        'pool_auc': auc(p_pool, y_pool),
        'pool_predicted_binder_share': float((p_pool > 0.5).mean()),
        'pool_mean_score': float(p_pool.mean()),
    }
    return p_pool, y_pool, record


def main():
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    device = 'cuda'
    tokens = tb.load_tokens(DATA_DIR, device)
    N = tokens['y'].size(0)
    quarter = [len(c) for c in np.array_split(np.arange(N), ROUNDS)]
    perm = np.random.RandomState(SEED).permutation(N)
    rounds, pool = [np.sort(perm[:quarter[0]])], np.sort(perm[quarter[0]:])
    records = []
    for r in range(1, ROUNDS - 1):
        p, y, rec = scoring_model(tokens, rounds, pool, device)
        top = np.argsort(-p, kind='stable')[:quarter[r]]
        rec |= {'round_chosen': r, 'chosen_n': int(len(top)), 'chosen_binder_rate': float(y[top].mean()),
                'chosen_min_score': float(p[top].min()), 'left_binder_rate': float(np.delete(y, top).mean())}
        records.append(rec)
        print(json.dumps(rec), flush=True)
        rounds.append(np.sort(pool[top]))
        pool = np.delete(pool, top)
    rounds.append(pool)
    task = np.full(N, -1)
    for r, rows in enumerate(rounds):
        task[rows] = r
    assert (task >= 0).all() and np.bincount(task).tolist() == quarter
    OUT.write_text(''.join(map(str, task)) + '\n')
    (tb.REPO_ROOT / 'results' / 'p2_scoring.json').write_text(json.dumps(records, indent=1) + '\n')
    label = tokens['y'].argmax(1).numpy()
    print('sizes', quarter, 'binder rate', [round(float(label[task == r].mean()), 4) for r in range(ROUNDS)])


if __name__ == '__main__':
    main()
