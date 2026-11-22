"""Sequential MNIST for train_batched.py (stream 'seqmnist').

The positive control of findings.md, section 0e, item V1: the smallest benchmark
of Elenter et al. 2023. Five tasks of two classes in class order, one output
head of ten classes, a 784-100-100-10 MLP (Mammoth's 'mnistmlp'), each task seen
once. Only data and network live here; the replay, dual and memory code is that
of train_batched.py.
"""

import numpy as np
import torch
import torch.nn.functional as F

STREAM = 'seqmnist'
N_TASKS, HIDDEN = 5, 100
PARAMS = ('w1', 'b1', 'w2', 'b2', 'w3', 'b3')


def load_data(data_dir, device):
    """Train and test images grouped by task; the test images are the 'out' split."""
    from torchvision.datasets import MNIST
    sets = [MNIST(data_dir, train=train, download=True) for train in (True, False)]
    xs, ys, sizes, splits = [], [], [], {}
    for task in range(N_TASKS):
        n = []
        for ds in sets:
            keep = (ds.targets // 2) == task
            xs.append(ds.data[keep].flatten(1).float() / 255)
            ys.append(ds.targets[keep])
            n.append(int(keep.sum()))
        sizes.append(sum(n))
        splits[task] = (list(range(n[0])), list(range(n[0], sum(n))))
    y = torch.cat(ys)
    print(f"stream {STREAM}: train/test per task "
          f"{[(len(a), len(b)) for a, b in splits.values()]}", flush=True)
    return {
        'x': torch.cat(xs).to(device), 'y': F.one_hot(y, 10).float().to(device),
        'sizes': sizes, 'offsets': np.concatenate([[0], np.cumsum(sizes)[:-1]]),
        'input_shape': (784,), 'params': PARAMS,
        'splits': splits,          # fixed (train, test) keys of each task, for every seed
        'one_pass': True,          # each task's batches are drawn without replacement
        'phase_checkpoints': True, # also evaluate after the last step of each task
    }


def initial_weights(seed):
    """PyTorch's default initialization of the three linear layers."""
    torch.manual_seed(seed)
    layers = [torch.nn.Linear(784, HIDDEN), torch.nn.Linear(HIDDEN, HIDDEN),
              torch.nn.Linear(HIDDEN, 10)]
    return {f'{kind}{i + 1}': getattr(layer, name)
            for i, layer in enumerate(layers) for kind, name in (('w', 'weight'), ('b', 'bias'))}


def mlp(P, x):
    """x: [M, B, 784] or [B, 784] (shared by the runs) -> (features, logits)."""
    h = F.relu(x @ P['w1'].transpose(1, 2) + P['b1'].unsqueeze(1))
    h = F.relu(h @ P['w2'].transpose(1, 2) + P['b2'].unsqueeze(1))
    return h, h @ P['w3'].transpose(1, 2) + P['b3'].unsqueeze(1)


def forward(P, data, rows):
    return mlp(P, data['x'][rows])


@torch.no_grad()
def forward_all(P, data, chunk=10000):
    return torch.cat([mlp(P, x)[1] for x in data['x'].split(chunk)], dim=1)
