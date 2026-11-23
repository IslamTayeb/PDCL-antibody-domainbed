"""Train many independent runs in one process.

Every run of this study uses the same small network, so M runs can be trained
as one model with a leading "run" dimension: the convolutions become grouped
convolutions and each optimizer step updates all M runs at once. The runs stay
independent (separate weights, data order, memory, dual variables); only the
arithmetic is shared.

Semantics follow domainbed/scripts/train.py and domainbed/algorithms.py (ERM
and the ER family: Finetune, ER, ER_FF, PDCL_RS, PDCL). Initial weights, data
splits and the minibatch stream of each run are the same as in train.py, and
results are written in the same layout, so the analysis scripts read them
unchanged. Floating-point results are not bit-identical to train.py.

    python -m domainbed.scripts.train_batched --algorithms ERM PDCL --seeds 0 1 2
    python -m domainbed.scripts.train_batched --spec sweeps.json
"""

import argparse
import contextlib
import hashlib
import io
import itertools
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn.functional as F

from domainbed import algorithms, datasets, hparams_registry, seqmnist, streams
from domainbed.lib import misc

REPO_ROOT = Path(__file__).resolve().parents[2]
HOLDOUT_FRACTION = 0.2
AB_LEN = 298                       # heavy + light chain positions
RECENT = 200                       # losses averaged for the constraint level
ERM_FAMILY = ('ERM', 'IRM', 'VREx', 'GroupDRO', 'CORAL', 'SD')   # joint training
PARAMS = ('emb_ab', 'emb_ag', 'c1w', 'c1b', 'c2w', 'c2b', 'fw', 'fb', 'cw', 'cb')
REGRESSION_CLIP = (0.01, 0.99)     # quantiles ddG is clipped at before standardising (A4)


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def load_tokens(data_dir, device='cpu'):
    """Tokens and labels of the whole dataset in round order (cached on disk)."""
    cache = Path(data_dir) / 'abrosetta_tokens.pt'
    if cache.exists():
        d = torch.load(cache)
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            ds = datasets.AbRosetta(data_dir)
        toks, ys, sizes = [], [], []
        for env in ds:
            loader = torch.utils.data.DataLoader(
                env, batch_size=256, num_workers=4, collate_fn=misc.collate)
            xs, labels = zip(*loader)
            x, y = torch.cat(xs), torch.cat(labels)
            assert torch.equal(x, x.to(torch.uint8).float())
            # The network reads each position as the argmax of its one-hot row.
            toks.append(torch.cat([c.to(device).argmax(2).to(torch.uint8).cpu()
                                   for c in x.split(1024)]))
            ys.append(y)
            sizes.append(len(env))
        d = {'tok': torch.cat(toks), 'y': torch.cat(ys), 'sizes': sizes}
        torch.save(d, cache)
    return d


def regression_target(data_dir, labels=None):
    """The continuous label (hparam 'regression', A4), in the row order of the token
    cache: ddG clipped at fixed quantiles of the whole dataset, then centred and scaled
    by the mean and standard deviation of the clipped values. Returns (target [N],
    the value ddG = 0 maps to); a target below that value means 'binder'."""
    ddg = streams.frame(data_dir)['ddG'].values.astype(np.float64)
    lo, hi = np.quantile(ddg, REGRESSION_CLIP)
    clipped = np.clip(ddg, lo, hi)
    mean, sd = clipped.mean(), clipped.std()
    z = torch.as_tensor((clipped - mean) / sd, dtype=torch.float32)
    zero = float((0 - mean) / sd)
    if labels is not None:                             # same rows as the token cache
        assert torch.equal(z < zero, labels.argmax(1) == 1)
    return z, zero


def load_data(data_dir, device, stream='rounds', d=None, regression=False):
    """The dataset on the device, grouped into the tasks of the given stream."""
    d = d or load_tokens(data_dir, device)
    if regression:
        z, zero = regression_target(data_dir, d['y'])
    if stream != 'rounds':
        order, sizes = streams.task_order(data_dir, stream)
        order = torch.as_tensor(order)
        d = {'tok': d['tok'][order], 'y': d['y'][order], 'sizes': sizes}
        if regression:
            z = z[order]
        rate = [round(float(c.argmax(1).float().mean()), 3) for c in d['y'].split(sizes)]
        print(f"stream {stream}: sizes {sizes}, binder rate {rate}", flush=True)
    sizes = d['sizes']
    tok = d['tok'].to(device)
    data = {
        'tok': tok, 'y': d['y'].to(device), 'sizes': sizes,
        'offsets': np.concatenate([[0], np.cumsum(sizes)[:-1]]),
        'env': torch.cat([torch.full((n,), e) for e, n in enumerate(sizes)]).to(device),
        'input_shape': (tok.size(1), 22),
    }
    if regression:
        data['z'], data['z_zero'] = z.to(device), zero
    # Antigens repeat (a few hundred distinct ones), so at evaluation their
    # branch of the network is computed once per distinct antigen.
    data['ag_unique'], data['ag_inverse'] = torch.unique(
        tok[:, AB_LEN:], dim=0, return_inverse=True)
    # Token 0 is both padding and a residue that embeds to zero, so trailing
    # zeros are padding as far as the network is concerned.
    def true_length(t):
        positions = torch.arange(1, t.size(1) + 1, device=t.device)
        return ((t != 0) * positions).amax(1)
    data['ag_len'] = true_length(tok[:, AB_LEN:])
    data['ag_unique_len'] = true_length(data['ag_unique'])
    return data


def split_keys(n, trial_seed, env_i):
    """The in/out split of train.py: (in keys, out keys), in loader order."""
    keys = list(range(n))
    np.random.RandomState(misc.seed_hash(trial_seed, env_i)).shuffle(keys)
    n_out = int(n * HOLDOUT_FRACTION)
    return keys[n_out:], keys[:n_out]


def seed_antibody_codes(data_dir, stream):
    """The seed antibody of each example, as an integer code, in the row order of
    load_data for the given stream. The codes do not depend on the stream."""
    names = streams.seed_antibody(streams.frame(data_dir))
    codes = np.unique(names.values, return_inverse=True)[1]
    if stream != 'rounds':
        codes = codes[streams.task_order(data_dir, stream)[0]]
    return codes


def split_keys_unseen(codes_env, all_codes, trial_seed, env_i):
    """The split of hparam 'unseen_split' (M1): (train keys, validation-seen keys,
    validation-unseen keys) of one task.

    Per run seed, HOLDOUT_FRACTION of all seed antibodies of the dataset are held
    out entirely (the same antibodies on every stream and in every task); a task's
    examples of those antibodies are its validation-unseen set. The task's other
    examples are split as in split_keys: HOLDOUT_FRACTION of them, at random, are
    its validation-seen set, the rest its training split.
    """
    uniq = np.unique(all_codes)
    order = np.random.RandomState(misc.seed_hash('unseen_seed_antibodies', trial_seed)).permutation(uniq)
    held = order[:int(len(uniq) * HOLDOUT_FRACTION)]
    is_held = np.isin(codes_env, held)
    unseen = np.flatnonzero(is_held).tolist()
    keys = np.flatnonzero(~is_held).tolist()
    np.random.RandomState(misc.seed_hash(trial_seed, env_i)).shuffle(keys)
    n_out = int(len(keys) * HOLDOUT_FRACTION)
    return keys[n_out:], keys[:n_out], unseen


# --------------------------------------------------------------------------
# the network, with a leading run dimension on every parameter
# --------------------------------------------------------------------------
def branch_reference(P, name, tok):
    """The network as written in networks.py, with a run dimension: embedding,
    two convolutions, max-pooling. tok: [M, B, L] -> [M, B, 128]."""
    M, B, L = tok.shape
    emb = P[name]
    offset = torch.arange(M, device=tok.device).view(M, 1, 1) * emb.size(1)
    e = F.embedding(tok.long() + offset, emb.reshape(-1, emb.size(2)))     # [M, B, L, C]
    h = e.permute(1, 0, 3, 2).reshape(B, M * emb.size(2), L)
    h = F.relu(F.conv1d(h, P['c1w'].flatten(0, 1), P['c1b'].flatten(), stride=2, groups=M))
    h = F.relu(F.conv1d(h, P['c2w'].flatten(0, 1), P['c2b'].flatten(), stride=2, groups=M))
    return torch.max(h, dim=2)[0].view(B, M, -1).transpose(0, 1)


def branch(P, name, tok):
    """Same function as branch_reference, computed faster.

    The input of the first convolution is an embedding of discrete tokens, so
    its output at a window is a sum over the window's offsets of entries of a
    table T[offset, token] = W[:, :, offset] @ embedding[token]. Building the
    table costs 22 * 10 products per run instead of one per position.
    """
    M, B, L = tok.shape
    emb, w1 = P[name], P['c1w']
    K, V, C = w1.size(3), emb.size(1), w1.size(1)
    table = torch.einsum('mock,mtc->mkto', w1, emb)                        # [M, K, V, C]
    windows = tok.long().unfold(2, K, 2)                                   # [M, B, L1, K]
    L1 = windows.size(2)
    index = (windows + torch.arange(K, device=tok.device) * V
             + torch.arange(M, device=tok.device).view(M, 1, 1, 1) * (K * V))
    h = F.embedding_bag(index.reshape(-1, K), table.reshape(-1, C), mode='sum')
    h = F.relu(h.view(M, B, L1, C) + P['c1b'][:, None, None])
    h = h.permute(1, 0, 3, 2).reshape(B, M * C, L1)
    h = F.relu(F.conv1d(h, P['c2w'].flatten(0, 1), P['c2b'].flatten(), stride=2, groups=M))
    return torch.max(h, dim=2)[0].view(B, M, -1).transpose(0, 1)


# A second-layer output sees 18 input positions, in steps of 4. Keeping 21
# positions beyond the longest sequence leaves at least one output that sees
# padding only, so max-pooling over the trimmed input equals max-pooling over
# the full one.
TRIM_MARGIN = 21


def antigen_branch(P, tok, length, fn=branch):
    """branch() on antigens, without convolving over most of the padding.

    Antigens are padded to 915 positions and average about 300. The examples of
    each run are sorted by length, so that position b holds every run's b-th
    longest antigen, and each slice of positions is trimmed to its longest one.
    tok: [M, B, L], length: [M, B] (positions up to the last non-padding token).
    """
    M, B, L = tok.shape
    length, order = length.sort(dim=1, descending=True)
    tok = tok.gather(1, order.unsqueeze(2).expand(-1, -1, L))
    longest = length.max(0).values.tolist()
    cuts = sorted({0, B // 16, B // 8, B // 4, B // 2, B})
    out = []
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        keep = longest[lo] + TRIM_MARGIN
        out.append(fn(P, 'emb_ag', tok[:, lo:hi, :(L if keep > L else keep)]))
    out = torch.cat(out, dim=1)
    return out.gather(1, order.argsort(1).unsqueeze(2).expand(-1, -1, out.size(2)))


def head(P, h_ab, h_ag):
    feats = torch.baddbmm(P['fb'].unsqueeze(1), torch.cat([h_ab, h_ag], dim=2),
                          P['fw'].transpose(1, 2))
    return feats, torch.baddbmm(P['cb'].unsqueeze(1), feats, P['cw'].transpose(1, 2))


def forward(P, data, rows, tok=None):
    """rows: [M, B] example indices -> (features [M, B, 256], logits [M, B, 2]).

    tok, if given, replaces the tokens of the rows (hparam replay_mask). It may
    only turn tokens into padding, so the stored antigen lengths stay upper
    bounds and the trimming in antigen_branch remains exact.
    """
    if 'x' in data:                                    # sequential MNIST
        assert tok is None
        return seqmnist.forward(P, data, rows)
    if tok is None:
        tok = data['tok'][rows]
    return head(P, branch(P, 'emb_ab', tok[:, :, :AB_LEN]),
                antigen_branch(P, tok[:, :, AB_LEN:], data['ag_len'][rows]))


def forward_reference(P, data, rows):
    tok = data['tok'][rows]
    return head(P, branch_reference(P, 'emb_ab', tok[:, :, :AB_LEN]),
                branch_reference(P, 'emb_ag', tok[:, :, AB_LEN:]))


@torch.no_grad()
def forward_all(P, data, rows_per_chunk=20000):
    """Logits of every run on every example of the dataset: [M, N, 2]."""
    if 'x' in data:                                    # sequential MNIST
        return seqmnist.forward_all(P, data)
    M = P['cb'].size(0)
    uniq, uniq_len = data['ag_unique'], data['ag_unique_len']
    step = max(16, rows_per_chunk // (2 * M))
    h_ag = torch.cat([antigen_branch(P, uniq[i:i + step].expand(M, -1, -1),
                                     uniq_len[i:i + step].expand(M, -1))
                      for i in range(0, uniq.size(0), step)], dim=1)
    step = max(1, rows_per_chunk // M)
    out = []
    for i in range(0, data['tok'].size(0), step):
        tok = data['tok'][i:i + step, :AB_LEN].expand(M, -1, -1)
        out.append(head(P, branch(P, 'emb_ab', tok),
                        h_ag[:, data['ag_inverse'][i:i + step]])[1])
    return torch.cat(out, dim=1)


@torch.no_grad()
def features_of(P, j, data, rows):
    """Normalized features of run j on the given examples (for farthest-first)."""
    Pj = {k: v[j:j + 1] for k, v in P.items()}
    feats = torch.cat([forward(Pj, data, chunk.unsqueeze(0))[0][0] for chunk in rows.split(256)])
    return F.normalize(feats, dim=1)


class Adam:
    """torch.optim.Adam on stacked parameters, with one learning rate per run."""

    def __init__(self, P, lr, weight_decay, betas=(0.9, 0.999), eps=1e-8):
        self.P, self.betas, self.eps, self.t = P, betas, eps, 0
        self.lr, self.wd = lr, weight_decay
        self.has_wd = float(weight_decay.abs().max()) > 0
        self.m = {k: torch.zeros_like(v) for k, v in P.items()}
        self.v = {k: torch.zeros_like(v) for k, v in P.items()}

    def reset(self):
        self.t = 0
        for k in self.P:
            self.m[k].zero_()
            self.v[k].zero_()

    @torch.no_grad()
    def step(self):
        self.t += 1
        b1, b2 = self.betas
        c1, c2 = 1 - b1 ** self.t, (1 - b2 ** self.t) ** 0.5
        for k, p in self.P.items():
            g = p.grad
            shape = (-1,) + (1,) * (p.dim() - 1)
            if k.startswith('emb'):
                g[:, 0] = 0                    # padding_idx=0 receives no gradient
            if self.has_wd:
                g = g + self.wd.view(shape) * p
            self.m[k].mul_(b1).add_(g, alpha=1 - b1)
            self.v[k].mul_(b2).addcmul_(g, g, value=1 - b2)
            denom = (self.v[k].sqrt() / c2).add_(self.eps)
            p.sub_((self.lr / c1).view(shape) * self.m[k] / denom)
            p.grad = None


# --------------------------------------------------------------------------
# jobs
# --------------------------------------------------------------------------
class Job:
    def __init__(self, algorithm, env, seed, steps, checkpoint_freq, hparams, out, data_dir,
                 stream='rounds', n_tasks=4):
        self.algorithm, self.env, self.seed, self.out = algorithm, env, seed, Path(out)
        self.stream, self.n_tasks = stream, n_tasks
        self.test_envs = [env] if env >= 0 else []
        self.hparams_json = hparams
        self.hparams = hparams_registry.default_hparams(algorithm)
        if hparams:
            self.hparams.update(json.loads(hparams))
        self.steps_arg, self.freq_arg, self.data_dir = steps, checkpoint_freq, data_dir
        self.n_steps = steps or datasets.AbRosetta.N_STEPS
        self.freq = checkpoint_freq or datasets.AbRosetta.CHECKPOINT_FREQ
        self.hparams['n_steps'] = self.n_steps
        self.train_envs = [e for e in range(n_tasks) if e not in self.test_envs]
        # hparam 'train_order' (T5; absent = index order, the behaviour of every run
        # before T5): the order in which the training tasks are visited, a permutation
        # of the default train_envs. Phase d trains on task train_order[d]; every
        # task keeps its own train/validation split (keyed by its index, not its
        # position), and every logged per-task quantity indexed by k (dual_k,
        # mem_loss_k, val_loss_k, ...) refers to phase k, i.e. to task train_order[k].
        order = self.hparams.get('train_order')
        if order is not None:
            order = [int(e) for e in order]
            assert sorted(order) == self.train_envs, (order, self.train_envs)
            self.train_envs = order
        cls = algorithms.get_algorithm_class(algorithm)
        self.variant = algorithm if algorithm in ERM_FAMILY else ''
        # hparam 'regression' (A4, off by default): one output, mean squared error on
        # the standardised ddG in place of cross-entropy; everything else unchanged.
        self.regression = bool(self.hparams.get('regression', False))
        assert not self.regression or (algorithm in ('ERM', 'Finetune', 'ER', 'PDCL_RS', 'PDCL', 'ER_FF')
                                       and stream != seqmnist.STREAM), algorithm
        assert not self.regression or self.hparams.get('selection') not in ('dual', 'dual_stored')
        assert not self.regression or not self.hparams.get('balanced_loss', False)
        if algorithm in ERM_FAMILY:
            self.kind = 'erm'
        else:
            self.kind = 'replay' if cls.REPLAY else 'finetune'
            self.dual_weights, self.adaptive = cls.DUAL_WEIGHTS, cls.ADAPTIVE
            self.farthest = cls.SELECTION == 'farthest'
            # hparam selection='dual': store examples in proportion to their
            # sample-level dual variables (Elenter et al., Sec. 4). Off by default.
            self.dual_select = self.hparams.get('selection') == 'dual'
            # hparam selection='dual_stored' (V2): the same draw, as far as the paper
            # states it. Only stored examples have a dual variable (0 when stored,
            # updated when replayed, level sample_epsilon_scale * epsilon_k); a new
            # task's examples are stored at random (not specified in the paper) and
            # the draw by duals is used when an earlier task's share is cut down.
            # hparam sample_weights (with 'dual_stored', dual-weighted methods only):
            # each replayed example's loss is weighted by its own dual (PDCL-S).
            self.dual_stored = self.hparams.get('selection') == 'dual_stored'
            self.sample_weights = bool(self.hparams.get('sample_weights', False))
            assert not self.sample_weights or (self.dual_stored and self.dual_weights), algorithm
            assert not self.dual_stored or self.hparams.get('dual_source', 'memory') == 'memory'
            self.domain_steps = self.hparams['domain_steps']
            if self.domain_steps <= 0:
                self.domain_steps = max(1, self.n_steps // len(self.train_envs))

    @property
    def group(self):
        return (self.kind, len(self.train_envs), self.n_steps, self.freq,
                self.hparams['batch_size'], getattr(self, 'domain_steps', 0), self.variant,
                self.stream, self.regression)

    def args_record(self, code_hash):
        return {
            'algorithm': self.algorithm, 'batched': True, 'checkpoint_freq': self.freq_arg,
            'code_hash': code_hash, 'data_dir': self.data_dir,
            'dataset': 'SeqMNIST' if self.stream == seqmnist.STREAM else 'AbRosetta',
            'holdout_fraction': HOLDOUT_FRACTION, 'hparams': self.hparams_json,
            'hparams_seed': 0, 'output_dir': str(self.out), 'seed': self.seed,
            'steps': self.steps_arg, 'stream': self.stream, 'task': 'domain_generalization',
            'test_envs': self.test_envs, 'trial_seed': self.seed, 'use_esm': False,
        }

    def initial_weights(self, input_shape):
        """The weights train.py would start this run from."""
        if self.stream == seqmnist.STREAM:
            return seqmnist.initial_weights(self.seed)
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        cls = algorithms.get_algorithm_class(self.algorithm)
        with contextlib.redirect_stdout(io.StringIO()):
            algo = cls(input_shape, 1 if self.regression else 2, len(self.train_envs),
                       dict(self.hparams))
        f, c = algo.network[0], algo.network[1]
        return {'emb_ab': f.emb_ab.weight, 'emb_ag': f.emb_ag.weight,
                'c1w': f.conv_layers[0].weight, 'c1b': f.conv_layers[0].bias,
                'c2w': f.conv_layers[2].weight, 'c2b': f.conv_layers[2].bias,
                'fw': f.ffd.weight, 'fb': f.ffd.bias, 'cw': c.weight, 'cb': c.bias}


def partition_sizes(duals, adaptive, alpha, buffer_size):
    """Eq. 8: n_k = |B| (alpha * lambda_k / ||lambda||_1 + (1 - alpha) / t)."""
    t = duals.numel()
    uniform = torch.full((t,), 1.0 / t)
    total = duals.sum()
    if adaptive and total > 1e-8:
        share = alpha * duals / total + (1 - alpha) * uniform
    else:
        share = uniform
    return [int(s) for s in (buffer_size * share).floor()]


# --------------------------------------------------------------------------
# one group of runs that share a schedule
# --------------------------------------------------------------------------
def ranking_metrics(score, pred, y):
    """Metrics of hparam 'rank_metrics' (T6) on one set of examples: AUROC and
    AUPRC of the binder score (binders = class 1 are the positives), balanced
    accuracy and MCC of the argmax prediction, and accuracy of the same
    prediction (a check against the existing accuracy fields).
    score, pred, y: 1-d numpy arrays."""
    from sklearn import metrics as skm
    out = {'acc_rm': float((pred == y).mean()), 'n': int(y.size), 'pos': float(y.mean())}
    both = 0 < y.sum() < y.size
    out['auroc'] = float(skm.roc_auc_score(y, score)) if both else float('nan')
    out['auprc'] = float(skm.average_precision_score(y, score)) if both else float('nan')
    out['bacc'] = float(skm.balanced_accuracy_score(y, pred)) if both else float('nan')
    out['mcc'] = float(skm.matthews_corrcoef(y, pred))
    return out


def run_group(jobs, data, device, code_hash):
    kind, D, n_steps, freq, bs, domain_steps, variant, _, regression = jobs[0].group
    T = len(data['sizes'])                              # tasks in the stream
    M, N = len(jobs), data['y'].size(0)
    params = data.get('params', PARAMS)
    one_pass = data.get('one_pass', False)             # sequential MNIST only
    sizes, offsets = data['sizes'], data['offsets']
    ar = torch.arange(M, device=device)

    # ---- splits ----------------------------------------------------------
    # hparam 'unseen_split' (default off; M1): 20% of all seed antibodies are held
    # out of every training split. Each task then has a third part, validation-unseen
    # (its examples of held-out antibodies), next to train ('in') and validation
    # ('out', here validation-seen: held-out designs of antibodies that are trained on).
    unseen = [bool(job.hparams.get('unseen_split', False)) for job in jobs]
    K = 3 if any(unseen) else 2                         # parts per task
    split_cache = {}
    def split(seed, e, three=False):
        if (seed, e, three) not in split_cache:
            if three:
                lo = int(offsets[e])
                split_cache[seed, e, three] = split_keys_unseen(
                    data['seed_ab'][lo:lo + sizes[e]], data['seed_ab'], seed, e)
            else:
                split_cache[seed, e, three] = (data['splits'][e] if 'splits' in data
                                               else split_keys(sizes[e], seed, e))
        return split_cache[seed, e, three]

    in_len = torch.zeros(M, D, dtype=torch.long)
    in_tab = torch.zeros(M, D, max(sizes), dtype=torch.long)
    part = torch.zeros(M, N, dtype=torch.long)          # K * env + (0 in, 1 out, 2 unseen)
    for j, job in enumerate(jobs):
        for e in range(T):
            for s, keys in enumerate(split(job.seed, e, unseen[j])):
                part[j, offsets[e] + np.array(keys, dtype=np.int64)] = K * e + s
        for d, e in enumerate(job.train_envs):
            keys_in = split(job.seed, e, unseen[j])[0]
            in_len[j, d] = len(keys_in)
            in_tab[j, d, :len(keys_in)] = torch.as_tensor(keys_in) + int(offsets[e])
    in_tab, part = in_tab.to(device), part.to(device)
    part_count = torch.zeros(M, K * T, device=device).scatter_add_(
        1, part, torch.ones(M, N, device=device))
    steps_per_epoch = min(len(split(jobs[0].seed, e, unseen[0])[0]) for e in range(T)) / bs
    label = data['y'].argmax(1)
    rank = [bool(job.hparams.get('rank_metrics', False)) for job in jobs]
    assert not (any(rank) and regression)
    if regression:
        z = data['z']
        def example_loss(logits, rows):
            """Squared error of the single output on the standardised ddG."""
            return (logits[..., 0] - z[rows]) ** 2
    else:
        def example_loss(logits, rows):
            """Cross-entropy; logits [..., B, 2], rows [..., B]."""
            return -(F.log_softmax(logits, dim=-1) * data['y'][rows]).sum(-1)

    # ---- weights, optimizer, random streams ------------------------------
    init = [job.initial_weights(data['input_shape']) for job in jobs]
    P = {k: torch.stack([w[k].detach() for w in init]).to(device).requires_grad_()
         for k in params}
    lr_key = 'lr' if kind == 'erm' else 'primal_lr'
    opt = Adam(P, torch.tensor([job.hparams[lr_key] for job in jobs], device=device),
               torch.tensor([job.hparams['weight_decay'] for job in jobs],
                            dtype=torch.float32, device=device))
    batch_gen = [torch.Generator(device=device).manual_seed(job.seed) for job in jobs]
    np_rng = [np.random.RandomState(job.seed) for job in jobs]
    if one_pass:
        # One pass over each task: a random order of its examples, cut into batches.
        assert kind != 'erm' and domain_steps * bs <= int(in_len.min())
        order = torch.stack([torch.stack([
            torch.randperm(int(in_len[j, d]), device=device, generator=batch_gen[j])[:domain_steps * bs]
            for d in range(D)]) for j in range(M)])                      # [M, D, steps * bs]
    group_seed = int(hashlib.md5(','.join(str(j.out) for j in jobs).encode()).hexdigest(), 16)
    gen = torch.Generator(device=device).manual_seed(group_seed % (2 ** 31))

    # ---- state of the sequential methods ---------------------------------
    sequential = kind != 'erm'
    if sequential:
        # hparam 'full_memory' (default off): the memory of an earlier task is its
        # whole training split, so buffer_size and pool_size play no role.
        full = [bool(job.hparams.get('full_memory', False)) for job in jobs]
        cap = max(bs, max(job.hparams['buffer_size'] for job in jobs),
                  int(in_len.max()) if any(full) else 0)
        dual = torch.zeros(M, D, device=device)
        eps = torch.zeros(M, D, device=device)
        mem_idx = torch.zeros(M, D, cap, dtype=torch.long, device=device)
        mem_n = torch.zeros(M, D, dtype=torch.long, device=device)
        ring = torch.zeros(M, RECENT, device=device)
        ring_count = 0
        pools = [np.zeros(job.hparams['pool_size'], dtype=np.int64) for job in jobs]
        pool_n, seen = [0] * M, [0] * M
        dual_lr = torch.tensor([job.hparams['dual_lr'] for job in jobs], device=device).view(M, 1)
        use_dual = torch.tensor([getattr(job, 'dual_weights', False) for job in jobs],
                                device=device).view(M, 1)
        replay_weight = torch.tensor([job.hparams.get('replay_weight', 1.0) for job in jobs],
                                     device=device).view(M, 1)
        # Stored examples replayed per earlier task per step (hparam replay_batch;
        # absent or 0 = batch_size, the behaviour of every run before F2).
        replay_batch = torch.tensor([job.hparams.get('replay_batch', 0) or bs for job in jobs],
                                    device=device).clamp(max=bs).view(M, 1, 1)
        # Where a run measures the constraints of earlier tasks (hparam 'dual_source'):
        #   memory  on the batch it replays (default; the published method)
        #   val     on the task's validation examples (an oracle)
        #   split   on half of the task's stored examples, which is never replayed
        # src_idx holds the examples measured on; 'memory' runs leave it empty.
        source = [job.hparams.get('dual_source', 'memory') for job in jobs]
        assert set(source) <= {'memory', 'val', 'split'}, source
        assert not any(f and s == 'split' for f, s in zip(full, source))
        honest = torch.tensor([j for j, s in enumerate(source) if s != 'memory'],
                              dtype=torch.long, device=device)
        src_idx = torch.zeros(M, D, max(cap, max(sizes)), dtype=torch.long, device=device)
        src_n = torch.zeros(M, D, dtype=torch.long, device=device)
        for j, job in enumerate(jobs):
            for d, e in enumerate(job.train_envs if source[j] == 'val' else []):
                keys_out = split(job.seed, e, unseen[j])[1]
                src_idx[j, d, :len(keys_out)] = torch.as_tensor(keys_out, device=device) + int(offsets[e])
                src_n[j, d] = len(keys_out)
        src_gen = torch.Generator(device=device).manual_seed((group_seed + 1) % (2 ** 31))
        # Masking of stored examples (hparam replay_mask, a fraction; absent or 0 =
        # off, the behaviour of every run before A6). Each time a stored example is
        # replayed, each of its residues (heavy chain, light chain and antigen;
        # tokens 1-19, i.e. not padding and not an alignment gap, token 20) is replaced
        # by the padding token 0 with this probability, drawn afresh. Token 0 is also
        # methionine, which the network cannot tell from padding, so it has nothing to
        # mask. Current-task examples and every evaluation (checkpoints, mem_loss,
        # mem_acc) see the full input; replay_loss_k and, for PDCL, the dual update
        # are computed on the replayed batch, i.e. on the masked input.
        mask_p = torch.tensor([float(job.hparams.get('replay_mask', 0) or 0) for job in jobs],
                              device=device).view(M, 1, 1)
        any_mask = bool((mask_p > 0).any())
        assert not any_mask or 'x' not in data
        mask_gen = torch.Generator(device=device).manual_seed((group_seed + 2) % (2 ** 31))
        # Class-balanced loss on the current task's batch (hparam balanced_loss, off by
        # default): each class present gets half of the weight; no memory involved.
        balanced = torch.tensor([bool(job.hparams.get('balanced_loss', False)) for job in jobs],
                                device=device)
        any_balanced = bool(balanced.any())
        # Sample-level dual variables (hparam selection='dual'), one per example.
        dual_select = torch.tensor([job.dual_select for job in jobs], device=device).view(M, 1)
        any_dual_select = bool(dual_select.any())
        # selection='dual_stored': duals of stored examples only; level_mult is
        # epsilon(x, y) / epsilon_k (1.1 in the paper's Appendix A.10).
        dual_stored = torch.tensor([getattr(job, 'dual_stored', False) for job in jobs],
                                   device=device).view(M, 1)
        any_dual_stored = bool(dual_stored.any())
        sample_w = torch.tensor([getattr(job, 'sample_weights', False) for job in jobs],
                                device=device).view(M, 1)
        any_sample_w = bool(sample_w.any())
        if any_dual_select or any_dual_stored:
            ex_dual = torch.zeros(M, N, device=device)
            eps_scale = torch.tensor([job.hparams['epsilon_scale'] for job in jobs], device=device)
            eps_fixed = torch.tensor([job.hparams['epsilon'] for job in jobs], device=device)
            level_mult = torch.tensor(
                [float(job.hparams.get('sample_epsilon_scale', 1.1)) if getattr(job, 'dual_stored', False)
                 else 1.0 for job in jobs], device=device).view(M, 1)
            replay_mask = dual_select | dual_stored

    def sample_dual_step(rows, ce, level, valid=None, mask=None):
        """lambda_i <- [lambda_i + eta_d (loss_i - epsilon_i)]_+ on the given examples."""
        delta = dual_lr * (ce - level) * (dual_select if mask is None else mask)
        if valid is not None:
            delta = delta * valid
        ex_dual.scatter_add_(1, rows, delta)
        ex_dual.scatter_(1, rows, ex_dual.gather(1, rows).clamp(min=0))

    def selection_record(j, t, pool, keep):
        """What the dual-selected examples of task t look like against their pool."""
        Pj = {k: v[j:j + 1] for k, v in P.items()}
        logits = torch.cat([forward(Pj, data, c.unsqueeze(0))[1][0] for c in pool.split(256)])
        ce = -(F.log_softmax(logits, dim=1) * data['y'][pool]).sum(1)
        lam = ex_dual[j, pool]
        chosen = torch.isin(pool, keep)
        mean = lambda v, m: float(v[m].float().mean()) if bool(m.any()) else float('nan')
        every = torch.ones_like(chosen)
        r = {'task': t, 'pool_n': pool.numel(), 'kept_n': keep.numel(),
             'dual_nonzero': mean(lam > 0, every), 'dual_mean': mean(lam, every),
             'dual_max': float(lam.max()), 'dual_std': float(lam.std()),
             'kept_dual_nonzero': mean(lam > 0, chosen)}
        for name, m in (('pool', every), ('kept', chosen)):
            r[f'{name}_loss'] = mean(ce, m)
            r[f'{name}_binder'] = mean(label[pool], m)
            r[f'{name}_wrong'] = mean(logits.argmax(1) != label[pool], m)
        with open(REPO_ROOT / jobs[j].out / 'selection.jsonl', 'a') as f:
            f.write(json.dumps(r, sort_keys=True) + '\n')
    def cut_record(j, k, t, stored, keep):
        """selection='dual_stored': task k's stored examples before and after its share
        is cut at the end of phase t ('stored' is what a random cut keeps in expectation)."""
        Pj = {key: v[j:j + 1] for key, v in P.items()}
        logits = torch.cat([forward(Pj, data, c.unsqueeze(0))[1][0] for c in stored.split(256)])
        ce = -(F.log_softmax(logits, dim=1) * data['y'][stored]).sum(1)
        lam = ex_dual[j, stored]
        # keep is a subset of the slots of 'stored'; mark slots, not examples
        chosen = torch.zeros(stored.numel(), dtype=torch.bool, device=device)
        chosen[keep_slots[0]] = True
        mean = lambda v, m: float(v[m].float().mean()) if bool(m.any()) else float('nan')
        every = torch.ones_like(chosen)
        r = {'kind': 'cut', 'task': k, 'phase': t, 'stored_n': stored.numel(), 'kept_n': keep.numel(),
             'level': float(level_mult[j, 0] * eps[j, k]), 'task_dual': float(dual[j, k]),
             'dual_max': float(lam.max()), 'dual_sum': float(lam.sum())}
        for name, m in (('stored', every), ('kept', chosen)):
            r[f'{name}_dual_nonzero'] = mean(lam > 0, m)
            r[f'{name}_dual_mean'] = mean(lam, m)
            r[f'{name}_loss'] = mean(ce, m)
            r[f'{name}_binder'] = mean(label[stored], m)
            r[f'{name}_wrong'] = mean(logits.argmax(1) != label[stored], m)
        with open(REPO_ROOT / jobs[j].out / 'selection.jsonl', 'a') as f:
            f.write(json.dumps(r, sort_keys=True) + '\n')
    keep_slots = [None]                                # slots chosen by the last cut by duals
    t = 0                                              # current phase

    def select(j, rows, n, new_task=False):
        """n of the given examples: at random, or farthest-first in feature space."""
        size = rows.numel()
        n = min(n, size)
        if n == 0:
            keep_slots[0] = np.zeros(0, dtype=np.int64)
            return rows[:0]
        if jobs[j].dual_stored and not new_task:
            # Fill Buffer of the paper on an earlier task's stored examples: draw
            # without replacement with probability proportional to the sample duals;
            # once the positive duals run out, fill at random from the rest (ours).
            lam = ex_dual[j, rows].double().cpu().numpy()
            pos, zero = np.flatnonzero(lam > 0), np.flatnonzero(lam <= 0)
            if n >= size:
                slots = np.arange(size)
            elif pos.size >= n:
                slots = np_rng[j].choice(pos, n, replace=False, p=lam[pos] / lam[pos].sum())
            else:
                slots = np.concatenate([pos, np_rng[j].permutation(zero)[:n - pos.size]])
            keep_slots[0] = slots
            return rows[torch.as_tensor(slots, device=device)]
        if jobs[j].dual_select and n < size:
            # Fill Buffer of the paper: draw without replacement with probability
            # proportional to the sample duals (zero duals only once the rest ran out).
            w = ex_dual[j, rows].double().cpu().numpy() + 1e-8
            return rows[torch.as_tensor(np_rng[j].choice(size, n, replace=False, p=w / w.sum()),
                                        device=device)]
        if not jobs[j].farthest or n == size:
            return rows[torch.as_tensor(np_rng[j].permutation(size)[:n], device=device)]
        feats = features_of(P, j, data, rows)
        chosen = [int(np_rng[j].randint(size))]
        min_dist = 1 - feats @ feats[chosen[0]]
        for _ in range(n - 1):
            min_dist[chosen[-1]] = -1
            chosen.append(int(min_dist.argmax()))
            min_dist = torch.minimum(min_dist, 1 - feats @ feats[chosen[-1]])
        return rows[torch.tensor(chosen, device=device)]

    def loss_on(j, rows):
        """Mean loss of run j on the given examples."""
        Pj = {k: v[j:j + 1] for k, v in P.items()}
        logits = torch.cat([forward(Pj, data, c.unsqueeze(0))[1][0] for c in rows.split(256)])
        return float(example_loss(logits, rows).mean())

    def end_of_domain(t):
        """Phase t is over: set its constraint level and refill each memory."""
        recent = ring[:, :min(ring_count, RECENT)].double().mean(1).cpu()
        duals_cpu = dual.detach().cpu().float()
        for j, job in enumerate(jobs):
            scale = job.hparams['epsilon_scale']
            eps[j, t] = scale * float(recent[j]) if scale > 0 else job.hparams['epsilon']
            duals = duals_cpu[j, :t + 1].clone()
            if t > 0:
                duals[t] = duals[:t].mean()
            pool = torch.as_tensor(pools[j][:pool_n[j]], device=device)
            size = job.hparams['buffer_size']
            # 'split' keeps two disjoint memories of half the size: one to
            # replay and one to measure the constraints on.
            stores = [(mem_idx, mem_n, size)] if source[j] != 'split' else \
                [(mem_idx, mem_n, size // 2), (src_idx, src_n, size - size // 2)]
            if full[j]:
                stores, n_in = [], int(in_len[j, t])
                mem_idx[j, t, :n_in] = in_tab[j, t, :n_in]
                mem_n[j, t] = n_in
            for idx, count, size in stores:
                share = partition_sizes(duals, job.adaptive, job.hparams['alpha'], size)
                used = 0
                for k in range(t):
                    n_k = int(count[j, k])
                    stored = idx[j, k, :n_k].clone()
                    keep = select(j, stored, min(share[k], n_k))
                    if job.dual_stored and idx is mem_idx:
                        cut_record(j, k, t, stored, keep)
                    idx[j, k, :keep.numel()] = keep
                    count[j, k] = keep.numel()
                    used += keep.numel()
                keep = select(j, pool, size - used, new_task=True)
                idx[j, t, :keep.numel()] = keep
                count[j, t] = keep.numel()
                if job.dual_select and idx is mem_idx:
                    selection_record(j, t, pool, keep)
                pool = pool[~torch.isin(pool, keep)]
            pool_n[j], seen[j] = 0, 0
            if source[j] != 'memory' and scale > 0 and int(src_n[j, t]) > 0:
                # The constraint level is set where the constraint is measured.
                eps[j, t] = scale * loss_on(j, src_idx[j, t, :int(src_n[j, t])])
            # Task t is an earlier task from the next step on; its dual variable
            # starts at hparam 'dual_init' (absent or 0 = the published method).
            if job.hparams.get('dual_init', 0):
                dual[j, t] = float(job.hparams['dual_init'])

    # ---- logging ---------------------------------------------------------
    acc_keys = ['loss'] + (['current_loss'] + [f'replay_loss_{k}' for k in range(D - 1)]
                           if sequential else [])
    if variant in ('IRM', 'VREx', 'CORAL', 'SD'):
        acc_keys.append('penalty')

    # ---- the benchmark's joint-training methods ---------------------------
    def hp(name):
        return torch.tensor([float(job.hparams[name]) for job in jobs], device=device)
    if variant in ('IRM', 'VREx'):
        prefix = variant.lower()
        strength, anneal = hp(f'{prefix}_lambda'), jobs[0].hparams[f'{prefix}_penalty_anneal_iters']
        assert all(job.hparams[f'{prefix}_penalty_anneal_iters'] == anneal for job in jobs)
    elif variant == 'GroupDRO':
        eta, q = hp('groupdro_eta').view(M, 1), torch.ones(M, D, device=device)
    elif variant == 'CORAL':
        strength = hp('mmd_gamma')
    elif variant == 'SD':
        strength = hp('sd_reg')

    def joint_loss(step, feats, logits, y, ce):
        """(objective, logged loss, penalty) of each run; ce: [M, D * bs]."""
        env_loss = ce.view(M, D, bs).mean(2)
        if variant == 'ERM':
            return ce.mean(1), ce.mean(1), None
        if variant == 'SD':
            penalty = (logits ** 2).mean((1, 2))
            return ce.mean(1) + strength * penalty, ce.mean(1), penalty
        if variant == 'GroupDRO':
            with torch.no_grad():
                q.mul_((eta * env_loss).exp())
                q.div_(q.sum(1, keepdim=True))
            loss = (env_loss * q).sum(1)
            return loss, loss, None
        if variant == 'CORAL':
            f = feats.view(M, D, bs, -1)
            mean = f.mean(2)
            cent = f - mean.unsqueeze(2)
            cova = cent.transpose(2, 3) @ cent / (bs - 1)
            penalty = 0
            for a, b in itertools.combinations(range(D), 2):
                penalty = penalty + (mean[:, a] - mean[:, b]).pow(2).mean(1) \
                    + (cova[:, a] - cova[:, b]).pow(2).mean((1, 2))
            penalty = penalty / (D * (D - 1) / 2)
            return env_loss.mean(1) + strength * penalty, env_loss.mean(1), penalty
        # IRM and V-REx: weight 1 until the anneal step, then the full penalty,
        # with the optimizer state reset at the switch.
        if step == anneal:
            opt.reset()
        weight = strength if step >= anneal else torch.ones_like(strength)
        if variant == 'VREx':
            mean = env_loss.mean(1)
            penalty = (env_loss - mean.unsqueeze(1)).pow(2).mean(1)
        else:
            # d/ds of the cross-entropy of (s * logits) at s = 1, on the even
            # and on the odd examples of each environment's batch.
            g = ((F.softmax(logits, dim=2) - y) * logits).sum(2).view(M, D, bs)
            penalty = (g[:, :, 0::2].mean(2) * g[:, :, 1::2].mean(2)).mean(1)
            mean = env_loss.mean(1)
        loss = mean + weight * penalty
        return loss, loss, penalty
    sums = {k: torch.zeros(M, device=device) for k in acc_keys}
    n_acc, t_acc = 0, time.time()
    for job in jobs:
        (REPO_ROOT / job.out).mkdir(parents=True, exist_ok=True)
        (REPO_ROOT / job.out / 'results.jsonl').unlink(missing_ok=True)
        (REPO_ROOT / job.out / 'selection.jsonl').unlink(missing_ok=True)

    def checkpoint(step):
        nonlocal n_acc, t_acc
        torch.cuda.synchronize()
        step_time = (time.time() - t_acc) / max(n_acc, 1)
        logits = forward_all(P, data)
        if regression:
            # 'acc' is the accuracy of the sign of the predicted ddG (binder = below zero)
            # and 'loss' the mean squared error on the standardised ddG.
            correct = ((logits[..., 0] < data['z_zero']) == (label == 1)).float()
            ce = (logits[..., 0] - z) ** 2
        else:
            correct = (logits.argmax(2) == label).float()
            ce = -(F.log_softmax(logits, dim=2) * data['y']).sum(2)
        acc = (torch.zeros(M, K * T, device=device).scatter_add_(1, part, correct)
               / part_count).cpu().numpy()
        loss = (torch.zeros(M, K * T, device=device).scatter_add_(1, part, ce)
                / part_count).cpu().numpy()
        n_correct = torch.zeros(M, K * T, device=device).scatter_add_(1, part, correct).cpu().numpy()
        counts = part_count.cpu().numpy()
        means = {k: (v / max(n_acc, 1)).cpu().numpy() for k, v in sums.items()}
        if sequential:
            state = {'dual': dual.cpu().numpy(), 'eps': eps.cpu().numpy(),
                     'buf': mem_n.cpu().numpy()}
            def stored_loss(idx, count):
                """Mean loss on each run's stored examples of each task (NaN if none)."""
                mask = torch.arange(idx.size(2), device=device) < count[:, :, None]
                total = (ce.gather(1, idx.flatten(1)).view(idx.shape) * mask).sum(2)
                return (total / count).cpu().numpy()
            state['mem_loss'] = stored_loss(mem_idx, mem_n)
            state['held_loss'] = stored_loss(src_idx, src_n)
            # Distinct examples among the stored ones (the pool samples the
            # phase's minibatch stream, so an example can be stored twice).
            ranked = torch.where(torch.arange(cap, device=device) < mem_n[:, :, None],
                                 mem_idx, -1).sort(2).values
            state['buf_unique'] = ((ranked[:, :, 1:] != ranked[:, :, :-1]).sum(2)
                                   + (ranked[:, :, 0] >= 0)).cpu().numpy()
            if 'split' in source:
                # Size of the held-back half (logging only; added for P1).
                ranked = torch.where(torch.arange(src_idx.size(2), device=device) < src_n[:, :, None],
                                     src_idx, -1).sort(2).values
                state['held_n'] = src_n.cpu().numpy()
                state['held_unique'] = ((ranked[:, :, 1:] != ranked[:, :, :-1]).sum(2)
                                        + (ranked[:, :, 0] >= 0)).cpu().numpy()
            stored =(torch.arange(cap, device=device) < mem_n[:, :, None]).float()
            mem_acc = ((correct.gather(1, mem_idx.flatten(1)).view(M, D, cap) * stored).sum(2)
                       / stored.sum(2)).cpu().numpy()                # nan for an empty memory
        mem_gb = torch.cuda.max_memory_allocated() / 2 ** 30
        if any(rank):
            # hparam 'rank_metrics' (T6, off by default): binder score = logit
            # difference, prediction = the argmax the accuracy fields use.
            score_np = (logits[..., 1] - logits[..., 0]).cpu().numpy()
            pred_np = logits.argmax(2).cpu().numpy()
            label_np, part_np = label.cpu().numpy(), part.cpu().numpy()
        for j, job in enumerate(jobs):
            r = {'step': step, 'epoch': step / steps_per_epoch, 'step_time': step_time,
                 'mem_gb': mem_gb}
            for k in acc_keys:
                r[k] = float(means[k][j])
            if sequential:
                for k in range(D - 1):
                    r[f'dual_{k}'] = float(state['dual'][j, k])
                    r[f'eps_{k}'] = float(state['eps'][j, k])
                    r[f'buf_{k}'] = float(state['buf'][j, k])
                    r[f'buf_unique_{k}'] = float(state['buf_unique'][j, k])
                    # Loss on the examples the run replays, and on the task's validation set.
                    r[f'mem_loss_{k}'] = float(state['mem_loss'][j, k])
                    r[f'val_loss_{k}'] = float(loss[j, K * job.train_envs[k] + 1])
                    if source[j] == 'split':
                        r[f'held_loss_{k}'] = float(state['held_loss'][j, k])
                        r[f'held_n_{k}'] = float(state['held_n'][j, k])
                        r[f'held_unique_{k}'] = float(state['held_unique'][j, k])
                    r[f'mem_acc_{k}'] = float(mem_acc[j, k])
            for e in range(T):
                r[f'env{e}_in_acc'] = float(acc[j, K * e])
                r[f'env{e}_out_acc'] = float(acc[j, K * e + 1])
                r[f'env{e}_in_loss'] = float(loss[j, K * e])
                r[f'env{e}_out_loss'] = float(loss[j, K * e + 1])
                if regression:                     # the same numbers under their own names
                    r[f'env{e}_out_mse'], r[f'env{e}_out_sign_acc'] = r[f'env{e}_out_loss'], r[f'env{e}_out_acc']
                    r[f'env{e}_in_mse'], r[f'env{e}_in_sign_acc'] = r[f'env{e}_in_loss'], r[f'env{e}_in_acc']
            val = [K * e + 1 for e in job.train_envs]
            r['agg_val_acc'] = float(acc[j, val].sum() / (len(val) + 1e-9))
            r['agg_val_loss'] = float(loss[j, val].mean())
            if unseen[j]:
                # 'out' / 'agg_val' are validation-seen; the new keys are validation-unseen.
                for e in range(T):
                    r[f'env{e}_unseen_acc'] = float(acc[j, K * e + 2])
                    r[f'env{e}_unseen_loss'] = float(loss[j, K * e + 2])
                    for s, name in enumerate(('in', 'out', 'unseen')):
                        r[f'env{e}_{name}_n'] = int(counts[j, K * e + s])
                uns = [K * e + 2 for e in job.train_envs]
                r['agg_unseen_acc'] = float(acc[j, uns].mean())
                r['agg_unseen_loss'] = float(loss[j, uns].mean())
            test = [K * e + s for e in job.test_envs for s in range(K) if counts[j, K * e + s] > 0]
            r['agg_test_acc'] = (float(n_correct[j, test].sum() / counts[j, test].sum())
                                 if test else float('nan'))
            if rank[j]:
                # Held-out task: all its examples (the rows of agg_test_acc).
                # Validation: the validation splits of the training tasks, pooled.
                sets = {'test': np.isin(part_np[j], test),
                        'val': np.isin(part_np[j], val)}
                for name, m in sets.items():
                    if m.any():
                        for k, v in ranking_metrics(score_np[j, m], pred_np[j, m], label_np[m]).items():
                            r[f'{name}_{k}'] = v
            r['hparams'] = job.hparams
            r['args'] = job.args_record(code_hash)
            with open(REPO_ROOT / job.out / 'results.jsonl', 'a') as f:
                f.write(json.dumps(r, sort_keys=True) + '\n')
        for v in sums.values():
            v.zero_()
        n_acc, t_acc = 0, time.time()

    # ---- training --------------------------------------------------------
    y1h = data['y']
    for step in range(n_steps):
        # The minibatch stream of train.py: one index batch per training env,
        # drawn in env order from the run's own generator.
        if one_pass:
            at = (step % domain_steps) * bs
            idx = order[:, :, at:at + bs]
        else:
            idx = torch.stack([torch.stack([
                torch.randint(int(in_len[j, d]), (bs,), device=device, generator=batch_gen[j])
                for d in range(D)]) for j in range(M)])                  # [M, D, bs]
        rows_env = in_tab.gather(2, idx)                                 # [M, D, bs]

        if not sequential:
            rows = rows_env.flatten(1)
            feats, logits = forward(P, data, rows)
            ce = (example_loss(logits, rows) if regression
                  else -(F.log_softmax(logits, dim=2) * y1h[rows]).sum(2))
            loss, shown, penalty = joint_loss(step, feats, logits, y1h[rows], ce)
        else:
            last = t + 1 == D
            cur_rows = rows_env[:, t]
            if kind == 'replay' and not last:
                # Reservoir sampling of the phase's stream into the staging pool.
                cur_cpu = cur_rows.cpu().numpy()
                for j in range(M):
                    size = pools[j].size
                    room = size - pool_n[j]
                    if room > 0:
                        take = min(room, bs)
                        pools[j][pool_n[j]:pool_n[j] + take] = cur_cpu[j, :take]
                        pool_n[j] += take
                    i = np.arange(max(room, 0), bs)
                    if i.size:
                        slot = np_rng[j].randint(0, seen[j] + i + 1)
                        hit = slot < size
                        pools[j][slot[hit]] = cur_cpu[j, i[hit]]
                    seen[j] += bs
            n_rep = t if kind == 'replay' else 0
            rows = cur_rows
            if n_rep:
                # A random batch from each earlier domain's memory.
                score = torch.rand(M, n_rep, cap, device=device, generator=gen)
                slots = torch.arange(cap, device=device)
                score[slots >= mem_n[:, :n_rep, None]] = 2.0
                pick = score.topk(bs, dim=2, largest=False).indices
                # topk returns the lowest scores in order, so its first
                # replay_batch entries are a uniform draw without replacement.
                valid = (torch.arange(bs, device=device)
                         < torch.minimum(mem_n[:, :n_rep, None], replay_batch)).float()
                rep_rows = mem_idx[:, :n_rep].gather(2, pick)
                rows = torch.cat([cur_rows, rep_rows.flatten(1)], dim=1)
            tok = None
            if n_rep and any_mask:
                tok = data['tok'][rows]                                  # a copy: [M, bs + n_rep * bs, L]
                stored = tok[:, bs:]
                drop = torch.rand(stored.shape, device=device, generator=mask_gen) < mask_p
                drop &= (stored >= 1) & (stored <= 19)
                tok[:, bs:] = stored.masked_fill(drop, 0)
            if regression:
                ce = example_loss(forward(P, data, rows, tok)[1], rows)
            else:
                ce = -(F.log_softmax(forward(P, data, rows, tok)[1], dim=2) * y1h[rows]).sum(2)
            cur = ce[:, :bs].mean(1)
            if any_balanced:
                pos = label[cur_rows].float()                            # [M, bs]
                n1 = pos.sum(1, keepdim=True)
                w = 0.5 * (pos / n1.clamp(min=1) + (1 - pos) / (bs - n1).clamp(min=1))
                both = ((n1 > 0) & (n1 < bs)).squeeze(1)                 # else: plain mean
                cur = torch.where(balanced & both, (w * ce[:, :bs]).sum(1), cur)
            loss = cur
            if n_rep:
                has = (mem_n[:, :n_rep] > 0).float()
                rep = (ce[:, bs:].view(M, n_rep, bs) * valid).sum(2) / valid.sum(2).clamp(min=1)
                weight = torch.where(use_dual, dual[:, :n_rep], replay_weight.expand(M, n_rep))
                loss = cur + (has * weight * (rep - eps[:, :n_rep])).sum(1)
                if any_sample_w:
                    # PDCL-S: mean over the replayed examples of lambda_i (loss_i - epsilon_i)
                    lam = ex_dual.gather(1, rows[:, bs:]).view(M, n_rep, bs)
                    slack = ce[:, bs:].view(M, n_rep, bs) - (level_mult * eps[:, :n_rep]).unsqueeze(2)
                    by_sample = (lam * slack * valid).sum(2) / valid.sum(2).clamp(min=1)
                    loss = torch.where(sample_w.squeeze(1), cur + (has * by_sample).sum(1), loss)

        loss.sum().backward()
        opt.step()

        with torch.no_grad():
            sums['loss'] += (loss if sequential else shown).detach()
            if not sequential and penalty is not None:
                sums['penalty'] += penalty.detach()
            if sequential:
                sums['current_loss'] += cur.detach()
                ring[:, ring_count % RECENT] = cur.detach()
                ring_count += 1
                if n_rep:
                    rep = rep.detach()
                    measured, has_src = rep, has
                    if honest.numel():
                        # These runs measure loss_k on a batch of examples they do not replay.
                        n_src = src_n[honest, :n_rep]
                        pick = torch.rand(honest.numel(), n_rep, bs, device=device, generator=src_gen)
                        pick = (pick * n_src[:, :, None]).long().clamp(max=src_idx.size(2) - 1)
                        src_rows = src_idx[honest, :n_rep].gather(2, pick).flatten(1)
                        logits = forward({k: v[honest] for k, v in P.items()}, data, src_rows)[1]
                        src_ce = (example_loss(logits, src_rows) if regression
                                  else -(F.log_softmax(logits, dim=2) * y1h[src_rows]).sum(2))
                        measured, has_src = rep.clone(), has.clone()
                        measured[honest] = src_ce.view(-1, n_rep, bs).mean(2)
                        has_src[honest] = (n_src > 0).float()
                    # Dual ascent: lambda_k <- [lambda_k + eta_d (loss_k - epsilon_k)]_+
                    stepped = torch.clamp(dual[:, :n_rep] + dual_lr * (measured - eps[:, :n_rep]), min=0)
                    dual[:, :n_rep] = torch.where(use_dual & (has_src > 0), stepped, dual[:, :n_rep])
                    for k in range(n_rep):
                        sums[f'replay_loss_{k}'] += rep[:, k] * has[:, k]
                if (any_dual_select or any_dual_stored) and kind == 'replay':
                    ce = ce.detach()
                    if not last and any_dual_select:
                        # Current task: its constraint level is not fixed until the
                        # phase ends, so use the level it would get now.
                        recent = ring[:, :min(ring_count, RECENT)].mean(1)
                        level = torch.where(eps_scale > 0, eps_scale * recent, eps_fixed)
                        sample_dual_step(cur_rows, ce[:, :bs], level.view(M, 1))
                    if n_rep:
                        sample_dual_step(rows[:, bs:], ce[:, bs:],
                                         (level_mult * eps[:, :n_rep]).repeat_interleave(bs, dim=1),
                                         valid.expand(M, n_rep, bs).flatten(1), replay_mask)
                if (step + 1) % domain_steps == 0 and not last:
                    if kind == 'replay':
                        end_of_domain(t)
                    t += 1
                    ring_count = 0
            n_acc += 1
            phase_end = (data.get('phase_checkpoints', False) and sequential
                         and (step + 1) % domain_steps == 0)
            if step % freq == 0 or step == n_steps - 1 or phase_end:
                checkpoint(step)

    for job in jobs:
        (REPO_ROOT / job.out / 'done').write_text('done')


# --------------------------------------------------------------------------
def build_jobs(spec, data_dir):
    jobs = []
    stream = spec.get('stream') or 'rounds'
    if stream == seqmnist.STREAM:
        n_tasks = seqmnist.N_TASKS
    else:
        n_tasks = 4 if stream == 'rounds' else len(streams.task_order(data_dir, stream)[1])
    # Leave one task out: by default every task of the stream, not the four of
    # 'rounds' (T1; streams with T != 4 tasks exist since seed:random:T).
    envs = spec.get('envs', list(range(n_tasks)))
    for alg, env, seed in itertools.product(spec['algorithms'], envs, spec.get('seeds', [0, 1, 2])):
        tag = spec.get('tag')
        out = Path(spec.get('output_root', 'outputs/sweep')) / (alg + (f"__{tag}" if tag else "")) \
            / f"env{env}_seed{seed}"
        if (REPO_ROOT / out / 'done').exists():
            continue
        hp = spec.get('hparams')
        jobs.append(Job(alg, env, seed, spec.get('steps'), spec.get('checkpoint_freq'),
                        json.dumps(hp) if isinstance(hp, dict) else hp, out, data_dir,
                        stream, n_tasks))
    return jobs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--spec', help='JSON file with a list of sweeps (same fields as the flags)')
    p.add_argument('--algorithms', nargs='+', default=['ERM', 'Finetune', 'ER', 'ER_FF', 'PDCL_RS', 'PDCL'])
    p.add_argument('--envs', nargs='+', type=int, default=[0, 1, 2, 3])
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    p.add_argument('--output_root', default='outputs/sweep')
    p.add_argument('--data_dir', default='data')
    p.add_argument('--steps', type=int, default=None)
    p.add_argument('--checkpoint_freq', type=int, default=None)
    p.add_argument('--hparams', default=None)
    p.add_argument('--tag', default=None)
    p.add_argument('--stream', default='rounds',
                   help='how the examples are grouped into tasks (see domainbed/streams.py)')
    p.add_argument('--max_models', type=int, default=96, help='runs trained together')
    p.add_argument('--dry_run', action='store_true')
    args = p.parse_args()

    if args.spec:
        specs = json.loads(Path(args.spec).read_text())
    else:
        specs = [{k: getattr(args, k) for k in (
            'algorithms', 'envs', 'seeds', 'output_root', 'steps', 'checkpoint_freq',
            'hparams', 'tag', 'stream')}]
    jobs = [job for spec in specs for job in build_jobs(spec, args.data_dir)]
    groups = {}
    for job in jobs:
        groups.setdefault(job.group, []).append(job)
    chunks = [g[i:i + args.max_models] for g in groups.values()
              for i in range(0, len(g), args.max_models)]
    print(f"{len(jobs)} runs in {len(chunks)} batches", flush=True)
    if args.dry_run or not jobs:
        for chunk in chunks:
            print(chunk[0].group, len(chunk))
        return

    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    device = 'cuda'
    root = Path(__file__).resolve().parents[1]
    code_files = sorted(f for f in root.rglob('*.py')
                        if f.parent != root / 'scripts' or f.name in ('train.py', 'train_batched.py'))
    code_hash = hashlib.sha256(b''.join(f.read_bytes() for f in code_files)).hexdigest()[:12]
    tokens, data, loaded = None, None, None
    for i, chunk in enumerate(chunks):
        if (chunk[0].stream, chunk[0].regression) != loaded:
            loaded = (chunk[0].stream, chunk[0].regression)
            if loaded[0] == seqmnist.STREAM:
                data = seqmnist.load_data(args.data_dir, device)
            else:
                tokens = tokens or load_tokens(args.data_dir, device)
                data = load_data(args.data_dir, device, loaded[0], tokens, loaded[1])
        start = time.time()
        print(f"batch {i + 1}/{len(chunks)}: {len(chunk)} runs {chunk[0].group}", flush=True)
        if any(job.hparams.get('unseen_split', False) for job in chunk) and 'seed_ab' not in data:
            data['seed_ab'] = seed_antibody_codes(args.data_dir, loaded[0])
        run_group(chunk, data, device, code_hash)
        print(f"  finished in {time.time() - start:.0f}s", flush=True)
    print("all jobs finished")


if __name__ == '__main__':
    main()
