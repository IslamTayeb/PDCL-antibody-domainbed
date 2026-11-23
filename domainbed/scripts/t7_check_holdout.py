"""T7: check that the held-out task never enters a training batch.

    CUDA_VISIBLE_DEVICES=0 python -m domainbed.scripts.t7_check_holdout --data_dir DATA

Runs short (300-step) copies of the two T7 configurations with the trainers
unchanged, except that the function which turns training rows into logits is
wrapped to record which task every training row belongs to:

  (ii) train_batched.py, stream 'target', joint ERM, envs [0, 1, 2, 3], seeds 0-1
       (train_batched.forward; with ERM it is called only on training batches,
       evaluation goes through forward_all);
  (i)  train_a3.py, model esm_mlp, stream 'rounds', joint ERM, envs [0, 1, 2, 3],
       seed 0 (ESMMLP.logits, recorded only while gradients are enabled, i.e.
       not at checkpoints, which run under no_grad).

For every run it asserts that the tasks seen in training are exactly the three
training tasks and that the held-out task contributes no row, and prints the
row counts per task. Output goes to outputs/t7_check (not kept).
"""
import argparse
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from domainbed.scripts import train_a3 as ta
from domainbed.scripts import train_batched as tb

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT = 'outputs/t7_check'


def check_batched(data_dir, device):
    data = tb.load_data(data_dir, device, 'target')
    spec = {'stream': 'target', 'algorithms': ['ERM'], 'seeds': [0, 1], 'envs': [0, 1, 2, 3],
            'steps': 300, 'checkpoint_freq': 100, 'output_root': f'{OUT}/seqcnn'}
    jobs = tb.build_jobs(spec, data_dir)
    seen = [Counter() for _ in jobs]
    original = tb.forward

    def recording(P, data_, rows, tok=None):
        env = data_['env'][rows].cpu().numpy()          # [M, B]
        for j in range(env.shape[0]):
            seen[j].update(env[j].tolist())
        return original(P, data_, rows, tok)

    tb.forward = recording
    try:
        tb.run_group(jobs, data, device, 'check')
    finally:
        tb.forward = original
    for job, c in zip(jobs, seen):
        print(f"seqcnn target  held out {job.test_envs}  rows per task {dict(sorted(c.items()))}")
        assert set(c) == set(job.train_envs), (job.test_envs, c)


def check_a3(data_dir, device):
    data = ta.load_data(data_dir, device, 'rounds')
    spec = {'model': 'esm_mlp', 'stream': 'rounds', 'algorithms': ['ERM'], 'seeds': [0],
            'envs': [0, 1, 2, 3], 'steps': 300, 'checkpoint_freq': 100, 'hparams': {'lr': 1e-05},
            'output_root': f'{OUT}/esm'}
    env_of = data['env'].cpu().numpy() if 'env' in data else np.repeat(
        np.arange(len(data['sizes'])), data['sizes'])
    original = ta.ESMMLP.logits
    for job in ta.build_jobs(spec):
        c = Counter()

        def recording(self, rows):
            if torch.is_grad_enabled():
                c.update(env_of[rows.cpu().numpy()].tolist())
            return original(self, rows)

        ta.ESMMLP.logits = recording
        try:
            ta.run(job, data, device, 'check')
        finally:
            ta.ESMMLP.logits = original
        print(f"esm_mlp rounds  held out {job.test_envs}  rows per task {dict(sorted(c.items()))}")
        assert set(c) == set(job.train_envs), (job.test_envs, c)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', default='data')
    args = p.parse_args()
    device = 'cuda'
    check_batched(args.data_dir, device)
    check_a3(args.data_dir, device)
    shutil.rmtree(REPO_ROOT / OUT, ignore_errors=True)
    print("held-out task excluded from training in every run: OK")


if __name__ == '__main__':
    main()
