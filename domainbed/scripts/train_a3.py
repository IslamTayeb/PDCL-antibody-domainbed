"""A3: one-run-at-a-time trainer with a choice of model.

    CUDA_VISIBLE_DEVICES=5 python -m domainbed.scripts.train_a3 --spec results/a3_sweeps.json

train_batched.py stacks many copies of the SeqCNN in one model and cannot train
anything else. This trainer runs the same methods (ERM, Finetune, ER, PDCL_RS)
on any model that maps example indices to logits, one run after another in one
process. Method semantics follow domainbed/algorithms.py and train_batched.py:

  * per-seed 80/20 split of every task (train_batched.split_keys, seed_hash);
  * the minibatch stream of train.py: at every step one index batch of 32 per
    training task, drawn in task order from the run's own generator (a
    sequential method uses the batch of its current task only);
  * ER: per earlier task, the loss on a batch of up to 32 stored examples,
    drawn without replacement from that task's memory, with weight 1;
  * PDCL_RS: that term weighted by lambda_k, and after the optimizer step
    lambda_k <- [lambda_k + dual_lr (replay loss_k - epsilon_k)]_+ with the
    replay loss measured before the step; epsilon_k = epsilon_scale * the mean
    current-task loss over the last 200 steps of task k's phase;
  * memory: a reservoir (pool_size) of the phase's minibatch stream; at the end
    of phase t the buffer is partitioned (Eq. 8 with alpha for PDCL_RS, uniform
    for ER), earlier tasks are cut down at random to their share and task t gets
    the rest, drawn at random from the reservoir.

results.jsonl has the layout of train_batched.py (stream_analysis.run_row reads
it): per checkpoint the accuracy and loss of both splits of every task, the
dual variables, constraint levels, memory sizes, and the loss on the stored
examples next to the validation loss of the same task.

Models (spec field 'model'):
  seqcnn     the benchmark's SeqCNN, initialized as in train.py (trainer check)
  esm_mlp    frozen ESM-2 650M, mean-pooled per chain; standardized
             [heavy, light, antigen] (3 x 1280) -> 512 -> 512 -> 2 (ReLU)
  esm_conv   frozen ESM-2 650M per residue in the AHo layout; the SeqCNN with
             its token embeddings replaced by a linear map 1280 -> 64 (one for
             the antibody, one for the antigen)
  esm_ft     ESM-2 8M (esm2_t6_8M_UR50D), all weights trained, applied to the
             heavy and the light chain (bfloat16 autocast, float32 weights);
             mean over residues of the last layer;
             the antigen enters as its frozen, standardized ESM-2 650M mean
             embedding; [heavy, light, antigen] (320 + 320 + 1280) -> 512 -> 2
"""

import argparse
import copy
import hashlib
import itertools
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from domainbed import algorithms, hparams_registry, streams
from domainbed.scripts import train_batched as tb

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE = REPO_ROOT / 'outputs' / 'a3_cache'
RECENT = tb.RECENT
SEQUENTIAL = ('Finetune', 'ER', 'PDCL_RS')
GAPS = '-.'
_cache = {}


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def load_data(data_dir, device, stream):
    if 'tokens' not in _cache:
        _cache['tokens'] = tb.load_tokens(data_dir, device)
    data = tb.load_data(data_dir, device, stream, _cache['tokens'])
    N = data['y'].size(0)
    order = np.arange(N) if stream == 'rounds' else streams.task_order(data_dir, stream)[0]
    data['orig'] = torch.as_tensor(np.asarray(order), device=device)   # row of the token cache
    data['data_dir'] = data_dir
    return data


def embeddings(device, per_residue):
    """The frozen ESM-2 650M embeddings (a3_embed.py), on the device."""
    if 'emb' not in _cache:
        _cache['emb'] = torch.load(CACHE / 'esm2_650M.pt')
    e, key = _cache['emb'], ('res' if per_residue else 'mean', str(device))
    if key not in _cache:
        if per_residue:
            _cache[key] = {k: e[k].to(device) for k in ('h_res', 'l_res', 'ag_res', 'ag_len', 'ag_index')}
        else:
            z = lambda x: (x - x.mean(0)) / (x.std(0) + 1e-6)
            ag = e['ag_mean'][e['ag_index']]
            _cache[key] = {'h': z(e['h_mean']).to(device), 'l': z(e['l_mean']).to(device),
                           'ag': z(ag).to(device)}
    return _cache[key]


# --------------------------------------------------------------------------
# models: logits(rows) for a 1-D tensor of example indices (stream order)
# --------------------------------------------------------------------------
class SeqCNNModel(nn.Module):
    def __init__(self, data, job):
        super().__init__()
        cls = algorithms.get_algorithm_class(job.algorithm)
        self.network = cls(data['input_shape'], 2, len(job.train_envs), dict(job.hparams)).network
        self.tok = data['tok']

    def logits(self, rows):
        return self.network(F.one_hot(self.tok[rows].long(), 22).float())


class ESMMLP(nn.Module):
    def __init__(self, data, job):
        super().__init__()
        e = embeddings(data['y'].device, per_residue=False)
        self.x = torch.cat([e['h'], e['l'], e['ag']], dim=1)
        self.orig = data['orig']
        self.net = nn.Sequential(nn.Linear(self.x.size(1), 512), nn.ReLU(),
                                 nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 2))

    def logits(self, rows):
        return self.net(self.x[self.orig[rows]])


class ESMConv(nn.Module):
    def __init__(self, data, job, d_model=64):
        super().__init__()
        self.e = embeddings(data['y'].device, per_residue=True)
        self.orig = data['orig']
        d = self.e['h_res'].size(2)
        self.proj_ab = nn.Linear(d, d_model, bias=False)     # gaps and padding stay zero
        self.proj_ag = nn.Linear(d, d_model, bias=False)
        self.conv = nn.Sequential(nn.Conv1d(d_model, d_model, 10, stride=2), nn.ReLU(),
                                  nn.Conv1d(d_model, 2 * d_model, 5, stride=2), nn.ReLU())
        self.ffd = nn.Linear(4 * d_model, 256)
        self.cls = nn.Linear(256, 2)

    def logits(self, rows):
        o, e = self.orig[rows], self.e
        ab = torch.cat([e['h_res'][o], e['l_res'][o]], dim=1).float()
        h_ab = self.conv(self.proj_ab(ab).transpose(1, 2)).max(2)[0]
        uniq, inverse = torch.unique(e['ag_index'][o], return_inverse=True)
        keep = min(int(e['ag_len'][uniq].max()) + tb.TRIM_MARGIN, e['ag_res'].size(1))
        ag = e['ag_res'][uniq, :keep].float()
        h_ag = self.conv(self.proj_ag(ag).transpose(1, 2)).max(2)[0][inverse]
        return self.cls(self.ffd(torch.cat([h_ab, h_ag], dim=1)))


def esm_forward(model, tok):
    """Last-layer representations of an esm.ESM2 model, [B, T, d].

    The same function as model(tok, repr_layers=[n])['representations'][n] for
    inputs without mask tokens (checked to 1e-5), with the attention computed by
    scaled_dot_product_attention instead of explicit [B * heads, T, T] maps,
    which is several times faster.
    """
    pad = tok.eq(model.padding_idx)
    x = model.embed_scale * model.embed_tokens(tok)
    if model.token_dropout:
        x = x * (1 - 0.15 * 0.8)                   # ESM-2's rescaling when no token is masked
    x = x * (~pad).unsqueeze(-1).type_as(x)
    mask = (~pad)[:, None, None, :]
    B, T, C = x.shape
    for layer in model.layers:
        a = layer.self_attn
        h = layer.self_attn_layer_norm(x)
        split = lambda z: z.view(B, T, a.num_heads, a.head_dim).transpose(1, 2)
        q, k, v = split(a.q_proj(h)), split(a.k_proj(h)), split(a.v_proj(h))
        q, k = a.rot_emb(q, k)
        h = F.scaled_dot_product_attention(q.to(v.dtype), k.to(v.dtype), v, attn_mask=mask)
        x = x + a.out_proj(h.transpose(1, 2).reshape(B, T, C))
        x = x + layer.fc2(F.gelu(layer.fc1(layer.final_layer_norm(x))))
    return model.emb_layer_norm_after(x)


class ESMFinetune(nn.Module):
    def __init__(self, data, job):
        super().__init__()
        import esm
        device = data['y'].device
        if 'esm8' not in _cache:
            model, alphabet = esm.pretrained.esm2_t6_8M_UR50D()
            df = streams.frame(data['data_dir'])
            convert = alphabet.get_batch_converter()
            toks = []
            for col in ('fv_heavy_aho', 'fv_light_aho'):
                seqs = [''.join(c for c in s if c not in GAPS) for s in df[col]]
                toks.append(convert([(str(i), s) for i, s in enumerate(seqs)])[2])
            L = max(t.size(1) for t in toks)
            toks = [F.pad(t, (0, L - t.size(1)), value=alphabet.padding_idx) for t in toks]
            tok = torch.stack(toks, dim=1)                                   # [N, 2, L]
            special = (tok == alphabet.padding_idx) | (tok == alphabet.cls_idx) | (tok == alphabet.eos_idx)
            _cache['esm8'] = (model, tok.to(device), (~special).to(device))
        model, self.tok, self.residue = _cache['esm8']
        self.esm = copy.deepcopy(model)
        self.ag = embeddings(device, per_residue=False)['ag']
        self.orig = data['orig']
        d = self.esm.embed_dim
        self.head = nn.Sequential(nn.Linear(2 * d + self.ag.size(1), 512), nn.ReLU(), nn.Linear(512, 2))

    def logits(self, rows):
        o = self.orig[rows]
        tok, m = self.tok[o].flatten(0, 1), self.residue[o].flatten(0, 1).unsqueeze(2)
        with torch.autocast('cuda', dtype=torch.bfloat16):      # weights and optimizer stay float32
            rep = esm_forward(self.esm, tok).float()
        pooled = (rep * m).sum(1) / m.sum(1)
        return self.head(torch.cat([pooled.view(len(rows), -1), self.ag[o]], dim=1))


MODELS = {'seqcnn': SeqCNNModel, 'esm_mlp': ESMMLP, 'esm_conv': ESMConv, 'esm_ft': ESMFinetune}
EVAL_CHUNK = {'seqcnn': 2048, 'esm_mlp': 20000, 'esm_conv': 1024, 'esm_ft': 1024}


# --------------------------------------------------------------------------
class Job:
    def __init__(self, spec, algorithm, env, seed, out):
        self.algorithm, self.env, self.seed, self.out = algorithm, env, seed, Path(out)
        self.model = spec.get('model', 'seqcnn')
        self.stream = spec.get('stream') or 'rounds'
        self.test_envs = [env] if env >= 0 else []
        self.train_envs = [e for e in range(4) if e not in self.test_envs]
        hp = spec.get('hparams')
        self.hparams_json = json.dumps(hp) if isinstance(hp, dict) else hp
        self.hparams = hparams_registry.default_hparams(algorithm)
        if hp:
            self.hparams.update(hp if isinstance(hp, dict) else json.loads(hp))
        self.n_steps, self.freq = spec['steps'], spec['checkpoint_freq']
        self.hparams['n_steps'] = self.n_steps
        self.sequential = algorithm in SEQUENTIAL
        assert self.sequential or algorithm == 'ERM', algorithm
        if self.sequential:
            self.replay = algorithm != 'Finetune'
            self.dual_weights = self.adaptive = algorithm == 'PDCL_RS'
            self.domain_steps = self.hparams['domain_steps']
            if self.domain_steps <= 0:
                self.domain_steps = max(1, self.n_steps // len(self.train_envs))

    def args_record(self, code_hash):
        return {'algorithm': self.algorithm, 'batched': False, 'trainer': 'train_a3',
                'model': self.model, 'checkpoint_freq': self.freq, 'code_hash': code_hash,
                'dataset': 'AbRosetta', 'holdout_fraction': tb.HOLDOUT_FRACTION,
                'hparams': self.hparams_json, 'hparams_seed': 0, 'output_dir': str(self.out),
                'seed': self.seed, 'steps': self.n_steps, 'stream': self.stream,
                'task': 'domain_generalization', 'test_envs': self.test_envs,
                'trial_seed': self.seed}


def run(job, data, device, code_hash):
    T = len(data['sizes'])
    sizes, offsets = data['sizes'], data['offsets']
    N, D, bs = data['y'].size(0), len(job.train_envs), job.hparams['batch_size']
    label, y1h = data['y'].argmax(1), data['y']

    # ---- splits ----------------------------------------------------------
    part = torch.zeros(N, dtype=torch.long)                 # 2 * task + (0 in, 1 out)
    in_rows = {}
    for e in range(T):
        keys_in, keys_out = tb.split_keys(sizes[e], job.seed, e)
        part[offsets[e] + np.array(keys_in)] = 2 * e
        part[offsets[e] + np.array(keys_out)] = 2 * e + 1
        in_rows[e] = (torch.as_tensor(keys_in) + int(offsets[e])).to(device)
    part = part.to(device)
    part_count = torch.zeros(2 * T, device=device).scatter_add_(0, part, torch.ones(N, device=device))
    steps_per_epoch = min(len(in_rows[e]) for e in range(T)) / bs

    # ---- model, optimizer, random streams (seeded as in train.py) ---------
    random.seed(job.seed)
    np.random.seed(job.seed)
    torch.manual_seed(job.seed)
    model = MODELS[job.model](data, job).to(device)
    lr = job.hparams['primal_lr' if job.sequential else 'lr']
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr,
                           weight_decay=job.hparams['weight_decay'])
    batch_gen = torch.Generator(device=device).manual_seed(job.seed)
    np_rng = np.random.RandomState(job.seed)
    gen = torch.Generator(device=device).manual_seed(
        int(hashlib.md5(str(job.out).encode()).hexdigest(), 16) % (2 ** 31))

    # ---- state of the sequential methods ----------------------------------
    dual = torch.zeros(D, device=device)
    eps = torch.zeros(D, device=device)
    memory = {}                                             # task -> stored example indices
    pool, pool_n, seen = np.zeros(job.hparams.get('pool_size', 0), dtype=np.int64), 0, 0
    recent = []                                             # current-task losses of this phase
    t = 0

    def end_of_domain(t):
        """Phase t is over: set its constraint level and refill the memory."""
        nonlocal pool_n, seen
        scale = job.hparams['epsilon_scale']
        eps[t] = scale * float(np.mean(recent[-RECENT:])) if scale > 0 else job.hparams['epsilon']
        duals = dual[:t + 1].detach().cpu().float().clone()
        if t > 0:
            duals[t] = duals[:t].mean()
        size = job.hparams['buffer_size']
        share = tb.partition_sizes(duals, job.adaptive, job.hparams['alpha'], size)
        used = 0
        for k in range(t):
            n_k = memory[k].numel()
            keep = np_rng.permutation(n_k)[:min(share[k], n_k)]
            memory[k] = memory[k][torch.as_tensor(keep, device=device, dtype=torch.long)]
            used += memory[k].numel()
        stored = pool[:pool_n]
        keep = np_rng.permutation(pool_n)[:min(size - used, pool_n)]
        memory[t] = torch.as_tensor(stored[keep], device=device, dtype=torch.long)
        pool_n, seen = 0, 0

    # ---- logging ------------------------------------------------------------
    acc_keys = ['loss'] + (['current_loss'] + [f'replay_loss_{k}' for k in range(D - 1)]
                           if job.sequential else [])
    sums = {k: 0.0 for k in acc_keys}
    n_acc, t_acc = 0, time.time()
    out = REPO_ROOT / job.out
    out.mkdir(parents=True, exist_ok=True)
    (out / 'results.jsonl').unlink(missing_ok=True)
    records = []

    @torch.no_grad()
    def checkpoint(step):
        nonlocal n_acc, t_acc
        torch.cuda.synchronize()
        step_time = (time.time() - t_acc) / max(n_acc, 1)
        model.eval()
        logits = torch.cat([model.logits(c).float()
                            for c in torch.arange(N, device=device).split(EVAL_CHUNK[job.model])])
        model.train()
        correct = (logits.argmax(1) == label).float()
        ce = -(F.log_softmax(logits, dim=1) * y1h).sum(1)
        n_correct = torch.zeros(2 * T, device=device).scatter_add_(0, part, correct)
        acc = (n_correct / part_count).cpu().numpy()
        loss = (torch.zeros(2 * T, device=device).scatter_add_(0, part, ce) / part_count).cpu().numpy()
        n_correct, counts = n_correct.cpu().numpy(), part_count.cpu().numpy()
        r = {'step': step, 'epoch': step / steps_per_epoch, 'step_time': step_time,
             'mem_gb': torch.cuda.max_memory_allocated() / 2 ** 30}
        for k in acc_keys:
            r[k] = sums[k] / max(n_acc, 1)
        if job.sequential:
            for k in range(D - 1):
                rows = memory.get(k)
                n_k = 0 if rows is None else rows.numel()
                r[f'dual_{k}'] = float(dual[k])
                r[f'eps_{k}'] = float(eps[k])
                r[f'buf_{k}'] = float(n_k)
                r[f'buf_unique_{k}'] = float(rows.unique().numel()) if n_k else 0.0
                # Loss on the examples the run replays, and on the task's validation set.
                r[f'mem_loss_{k}'] = float(ce[rows].mean()) if n_k else float('nan')
                r[f'mem_acc_{k}'] = float(correct[rows].mean()) if n_k else float('nan')
                r[f'val_loss_{k}'] = float(loss[2 * job.train_envs[k] + 1])
        for e in range(T):
            r[f'env{e}_in_acc'] = float(acc[2 * e])
            r[f'env{e}_out_acc'] = float(acc[2 * e + 1])
            r[f'env{e}_in_loss'] = float(loss[2 * e])
            r[f'env{e}_out_loss'] = float(loss[2 * e + 1])
        val = [2 * e + 1 for e in job.train_envs]
        r['agg_val_acc'] = float(acc[val].sum() / (len(val) + 1e-9))
        r['agg_val_loss'] = float(loss[val].mean())
        test = [2 * e + s for e in job.test_envs for s in (0, 1)]
        r['agg_test_acc'] = (float(n_correct[test].sum() / counts[test].sum())
                             if test else float('nan'))
        r['hparams'] = job.hparams
        r['args'] = job.args_record(code_hash)
        records.append(json.dumps(r, sort_keys=True))
        for k in sums:
            sums[k] = 0.0
        n_acc, t_acc = 0, time.time()

    # ---- training ---------------------------------------------------------
    model.train()
    for step in range(job.n_steps):
        # one index batch per training task, in task order, from the run's generator
        rows_env = [in_rows[e][torch.randint(len(in_rows[e]), (bs,), device=device, generator=batch_gen)]
                    for e in job.train_envs]
        if not job.sequential:
            rows = torch.cat(rows_env)
            ce = F.cross_entropy(model.logits(rows).float(), label[rows], reduction='none')
            loss = ce.mean()
            rep = {}
        else:
            last = t + 1 == D
            cur_rows = rows_env[t]
            if job.replay and not last:
                # reservoir sampling of the phase's stream into the staging pool
                cur_cpu = cur_rows.cpu().numpy()
                room = pool.size - pool_n
                if room > 0:
                    take = min(room, bs)
                    pool[pool_n:pool_n + take] = cur_cpu[:take]
                    pool_n += take
                i = np.arange(max(room, 0), bs)
                if i.size:
                    slot = np_rng.randint(0, seen + i + 1)
                    hit = slot < pool.size
                    pool[slot[hit]] = cur_cpu[i[hit]]
                seen += bs
            picks = {}
            for k in range(t if job.replay else 0):
                n_k = memory[k].numel()
                if n_k:
                    picks[k] = memory[k][torch.randperm(n_k, device=device, generator=gen)[:bs]]
            rows = torch.cat([cur_rows] + list(picks.values()))
            ce = F.cross_entropy(model.logits(rows).float(), label[rows], reduction='none')
            cur = ce[:bs].mean()
            loss, rep, at = cur, {}, bs
            for k, pick in picks.items():
                rep[k] = ce[at:at + pick.numel()].mean()
                at += pick.numel()
                weight = dual[k] if job.dual_weights else 1.0
                loss = loss + weight * (rep[k] - eps[k])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        with torch.no_grad():
            sums['loss'] += float(loss)
            if job.sequential:
                sums['current_loss'] += float(cur)
                recent.append(float(cur))
                for k, value in rep.items():
                    sums[f'replay_loss_{k}'] += float(value)
                    if job.dual_weights:
                        # dual ascent: lambda_k <- [lambda_k + eta_d (loss_k - epsilon_k)]_+
                        dual[k] = torch.clamp(dual[k] + job.hparams['dual_lr'] * (value.detach() - eps[k]), min=0)
                if (step + 1) % job.domain_steps == 0 and not last:
                    if job.replay:
                        end_of_domain(t)
                    t += 1
                    recent.clear()
            n_acc += 1
            if step % job.freq == 0 or step == job.n_steps - 1:
                checkpoint(step)

    (out / 'results.jsonl').write_text('\n'.join(records) + '\n')
    (out / 'done').write_text('done')


# --------------------------------------------------------------------------
def build_jobs(spec):
    jobs = []
    for alg, env, seed in itertools.product(spec['algorithms'], spec.get('envs', [-1]),
                                            spec.get('seeds', [0, 1, 2])):
        tag = spec.get('tag')
        out = Path(spec['output_root']) / (alg + (f"__{tag}" if tag else "")) / f"env{env}_seed{seed}"
        jobs.append(Job(spec, alg, env, seed, out))
    return jobs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--spec', required=True, help='JSON list of sweeps')
    p.add_argument('--only', default=None, help="run only sweeps whose 'part' field equals this")
    p.add_argument('--shard', default=None, help="'i/n': run jobs i, i+n, i+2n, ... of the list")
    p.add_argument('--reverse', action='store_true', help='take the list from its end')
    p.add_argument('--data_dir', default='data')
    p.add_argument('--dry_run', action='store_true')
    args = p.parse_args()
    specs = json.loads(Path(args.spec).read_text())
    jobs = [job for spec in specs if args.only in (None, spec.get('part')) for job in build_jobs(spec)]
    if args.shard:
        # disjoint lists for parallel processes (one per GPU): every n-th job from i
        # (of the full list, finished runs included, so the lists never overlap)
        i, n = (int(v) for v in args.shard.split('/'))
        jobs = jobs[i::n]
    jobs = [job for job in jobs if not (REPO_ROOT / job.out / 'done').exists()]
    if args.reverse:
        jobs = jobs[::-1]
    print(f"{len(jobs)} runs", flush=True)
    if args.dry_run or not jobs:
        return
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = 'cuda'
    root = Path(__file__).resolve().parents[1]
    code_files = sorted(f for f in root.rglob('*.py')
                        if f.parent != root / 'scripts'
                        or f.name in ('train.py', 'train_batched.py', 'train_a3.py', 'a3_embed.py'))
    code_hash = hashlib.sha256(b''.join(f.read_bytes() for f in code_files)).hexdigest()[:12]
    data, loaded, start = None, None, time.time()
    for i, job in enumerate(jobs):
        if job.stream != loaded:
            loaded = job.stream
            data = load_data(args.data_dir, device, loaded)
        # claim the run, so that parallel processes never train the same run twice
        (REPO_ROOT / job.out).mkdir(parents=True, exist_ok=True)
        try:
            os.mkdir(REPO_ROOT / job.out / 'claimed')
        except FileExistsError:
            continue
        t0 = time.time()
        run(job, data, device, code_hash)
        print(f"{i + 1}/{len(jobs)} {job.out} {time.time() - t0:.0f}s (total {time.time() - start:.0f}s)",
              flush=True)
    print("all jobs finished")


if __name__ == '__main__':
    main()
