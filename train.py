"""Train one model. This is the reference implementation: one run per process.

    python train.py --algorithm PDCL_RS --test_envs 0 --seed 0 --output_dir outputs/example

train_batched.py trains many runs at once and follows this file step for step.
"""
import argparse
import collections
import hashlib
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

import algorithms

N_STEPS = 15000
CHECKPOINT_FREQ = 500
HOLDOUT_FRACTION = 0.2
AMINO_ACIDS = ['M', 'N', 'P', 'Y', 'D', 'H', 'Q', 'C', 'K', 'G', 'R', 'S', 'E', 'I', 'L', 'T', 'F', 'V', 'A', 'W', '-', '.']


class SingleRound(Dataset):
    """One design round: one-hot heavy chain, light chain and padded antigen."""

    def __init__(self, df, max_target_len):
        self.df = df.reset_index(drop=True)
        self.max_target_len = max_target_len
        self.aa_to_int = {aa: i for i, aa in enumerate(AMINO_ACIDS)}

    def __len__(self):
        return len(self.df)

    def _onehot(self, seq):
        return F.one_hot(torch.tensor([self.aa_to_int[r] for r in seq]), num_classes=22)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        heavy = self._onehot(row['fv_heavy_aho'])
        light = self._onehot(row['fv_light_aho'])
        target = self._onehot(row['ag'])
        target = F.pad(target, pad=(0, 0, 0, self.max_target_len - target.shape[0]), value=22)
        light = F.pad(light, pad=(0, 0, 0, 149 - light.shape[0]), value=22)
        x = torch.cat([heavy, light, target], dim=0).float()
        y = F.one_hot(torch.tensor(int(row['is_binder'])), num_classes=2).float()
        return x, y


class AbRosetta:
    """Antibody DomainBed (Tagasovska et al., 2024): four design rounds as environments."""

    def __init__(self, root):
        path = os.path.join(root, 'abdb.csv')
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found. Download abdb.csv from https://zenodo.org/records/11446107.")
        df = pd.read_csv(path)
        df.dropna(subset=['ddG'], inplace=True)
        df.drop_duplicates(subset=['fv_heavy_aho', 'fv_light_aho', 'fv_light_aho_seed', 'fv_heavy_aho_seed', 'ddG'],
                           inplace=True, keep='first')
        df.drop_duplicates(subset=['seq_id'], inplace=True, keep='last')
        df['is_binder'] = df['ddG'] < 0.0
        assert np.all(df['fv_heavy_aho'].apply(len).values == 149)
        assert np.all(np.isin(df['fv_light_aho'].apply(len).values, [148, 149]))
        self.max_target_len = df['ag'].apply(len).max()
        self.input_shape = (149 + 149 + self.max_target_len, 22)
        self.datasets = [SingleRound(df[df['env'] == env], self.max_target_len) for env in sorted(df['env'].unique())]

    def __getitem__(self, index):
        return self.datasets[index]

    def __len__(self):
        return len(self.datasets)


def split_keys(n, seed, env_i):
    """The split of a round of n examples into a training part ('in') and a
    validation part ('out'): (in keys, out keys)."""
    keys = list(range(n))
    split_seed = int(hashlib.md5(str((seed, env_i)).encode("utf-8")).hexdigest(), 16) % (2**31)
    np.random.RandomState(split_seed).shuffle(keys)
    n_out = int(n * HOLDOUT_FRACTION)
    return keys[n_out:], keys[:n_out]


def collate(batch):
    xs, ys = zip(*batch)
    return torch.stack(xs), torch.stack(ys)


def evaluate(network, loader):
    """(accuracy, mean cross-entropy) of a classifier over a loader."""
    correct, loss, count = 0, 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            logits = network.predict(x)
            correct += logits.argmax(1).eq(y.argmax(1)).sum().item()
            loss += F.cross_entropy(logits, y, reduction='sum').item()
            count += len(x)
    return correct / count, loss / count


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default="data")
    parser.add_argument('--algorithm', default="ERM", choices=algorithms.ALGORITHMS)
    parser.add_argument('--hparams', help='JSON dict of hyperparameters that replace the defaults')
    parser.add_argument('--seed', type=int, default=0, help='data split, initialization and sampling order')
    parser.add_argument('--steps', type=int, default=N_STEPS)
    parser.add_argument('--checkpoint_freq', type=int, default=CHECKPOINT_FREQ)
    parser.add_argument('--test_envs', type=int, nargs='*', default=[0],
                        help='Held-out rounds. Pass the flag with no value to train on all four.')
    parser.add_argument('--output_dir', default="outputs/example")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    hparams = algorithms.default_hparams(args.algorithm)
    if args.hparams:
        hparams.update(json.loads(args.hparams))
    hparams['n_steps'] = args.steps
    print('Args:', vars(args))
    print('HParams:', hparams)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = AbRosetta(args.data_dir)
    in_splits, out_splits = [], []
    for env_i, env in enumerate(dataset):
        keys_in, keys_out = split_keys(len(env), args.seed, env_i)
        in_splits.append(Subset(env, keys_in))
        out_splits.append(Subset(env, keys_out))

    train_envs = [i for i in range(len(dataset)) if i not in args.test_envs]
    algorithm = getattr(algorithms, args.algorithm)(dataset.input_shape, 2, len(train_envs), hparams)
    algorithm.to(device)

    # The dataset is small: every split is built once and kept on the device as
    # uint8, and minibatches are sampled there with replacement.
    def materialise(split):
        xs, ys = zip(*DataLoader(split, batch_size=256, num_workers=2, collate_fn=collate))
        x, y = torch.cat(xs), torch.cat(ys)
        assert torch.equal(x, x.to(torch.uint8).float())
        return x.to(torch.uint8).to(device), y.to(device)

    def eval_batches(x, y):
        return [(x[i:i + 1024].float(), y[i:i + 1024]) for i in range(0, x.size(0), 1024)]

    def train_batches(tensors):
        generator = torch.Generator(device=device).manual_seed(args.seed)
        while True:
            batch = []
            for x, y in tensors:
                idx = torch.randint(x.size(0), (hparams['batch_size'],), device=device, generator=generator)
                batch.append((x[idx].float(), y[idx]))
            yield batch

    in_tensors = [materialise(env) for env in in_splits]
    out_tensors = [materialise(env) for env in out_splits]
    minibatches = train_batches([in_tensors[i] for i in train_envs])
    eval_tensors = {f'env{i}_in': t for i, t in enumerate(in_tensors)}
    eval_tensors.update({f'env{i}_out': t for i, t in enumerate(out_tensors)})

    steps_per_epoch = min(len(env) / hparams['batch_size'] for env in in_splits)
    checkpoint_vals = collections.defaultdict(list)
    for step in range(args.steps):
        step_start_time = time.time()
        step_vals = algorithm.update(next(minibatches))
        checkpoint_vals['step_time'].append(time.time() - step_start_time)
        for key, val in step_vals.items():
            checkpoint_vals[key].append(val)

        if step % args.checkpoint_freq == 0 or step == args.steps - 1:
            results = {'step': step, 'epoch': step / steps_per_epoch}
            for key, val in checkpoint_vals.items():
                # State variables are logged at the checkpoint, not averaged.
                is_state = key.startswith(('dual_', 'buf_', 'eps_'))
                results[key] = val[-1] if is_state else np.mean(val)
            losses = {}
            for name, tensors in eval_tensors.items():
                results[name + '_acc'], losses[name] = evaluate(algorithm, eval_batches(*tensors))

            # Validation accuracy and loss: means over the validation parts of the training rounds.
            results['agg_val_acc'] = float(np.mean([results[f'env{i}_out_acc'] for i in train_envs]))
            results['agg_val_loss'] = float(np.mean([losses[f'env{i}_out'] for i in train_envs]))

            # Test accuracy: over every example of the held-out rounds.
            n_correct, n_total = 0, 0
            for i in args.test_envs:
                for split, parts in (('in', in_splits), ('out', out_splits)):
                    n_correct += results[f'env{i}_{split}_acc'] * len(parts[i])
                    n_total += len(parts[i])
            results['agg_test_acc'] = n_correct / n_total if n_total else float('nan')
            results['mem_gb'] = torch.cuda.max_memory_allocated() / 1024 ** 3
            print({k: round(float(results[k]), 4) for k in ('step', 'loss', 'agg_val_acc', 'agg_val_loss', 'agg_test_acc')})

            results.update({'hparams': hparams, 'args': vars(args)})
            with open(os.path.join(args.output_dir, 'results.jsonl'), 'a') as f:
                f.write(json.dumps(results, sort_keys=True) + "\n")
            checkpoint_vals = collections.defaultdict(list)

    with open(os.path.join(args.output_dir, 'done'), 'w') as f:
        f.write('done')


if __name__ == "__main__":
    main()
