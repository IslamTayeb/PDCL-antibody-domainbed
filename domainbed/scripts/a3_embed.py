"""A3: frozen ESM-2 embeddings of every example, computed once.

    CUDA_VISIBLE_DEVICES=5 python -m domainbed.scripts.a3_embed

Model: ESM-2 650M (esm2_t33_650M_UR50D), last layer (33), each chain embedded on
its own (heavy chain, light chain, antigen), gaps of the AHo alignment removed
before the model sees the sequence. Two forms are stored, in the row order of
the token cache (round by round, the order of streams.frame):

    h_mean, l_mean [N, 1280]        mean over the residues of the chain
    ag_mean        [A, 1280]        the same for each distinct antigen
    h_res, l_res   [N, 149, 1280]   per residue, put back at the residue's AHo
                                    position (gap positions are zero), float16
    ag_res         [A, 915, 1280]   per residue, zero-padded, float16
    ag_index       [N]              which distinct antigen each example has
    ag_len         [A]

The cache (outputs/a3_cache/, about 9 GB) is not committed.
"""

import sys
from pathlib import Path

import numpy as np
import torch

from domainbed import streams

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE = REPO_ROOT / 'outputs' / 'a3_cache'
GAPS = '-.'


def strip(seq):
    return ''.join(c for c in seq if c not in GAPS)


@torch.no_grad()
def embed(model, alphabet, seqs, layer, device, tokens_per_batch=40000):
    """Per-residue embeddings of each distinct sequence: {seq: [len, d] float16 cpu}."""
    convert = alphabet.get_batch_converter()
    uniq = sorted(set(seqs), key=len, reverse=True)
    out, i = {}, 0
    while i < len(uniq):
        n = max(1, tokens_per_batch // (len(uniq[i]) + 2))
        batch = uniq[i:i + n]
        i += n
        _, _, tok = convert([(str(k), s) for k, s in enumerate(batch)])
        with torch.autocast('cuda', dtype=torch.float16):
            rep = model(tok.to(device), repr_layers=[layer])['representations'][layer]
        for s, r in zip(batch, rep):
            out[s] = r[1:len(s) + 1].float().cpu()
    return out


def main(data_dir='data'):
    import esm
    device = 'cuda'
    df = streams.frame(data_dir)
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = model.eval().to(device)
    layer, d = 33, 1280
    N = len(df)
    store = {}
    for name, col in (('h', 'fv_heavy_aho'), ('l', 'fv_light_aho')):
        aho = df[col].tolist()
        emb = embed(model, alphabet, [strip(s) for s in aho], layer, device)
        mean = torch.zeros(N, d)
        res = torch.zeros(N, 149, d, dtype=torch.float16)
        for i, s in enumerate(aho):
            e = emb[strip(s)]
            mean[i] = e.mean(0)
            pos = torch.tensor([p for p, c in enumerate(s) if c not in GAPS])
            res[i, pos] = e.half()
        store[f'{name}_mean'], store[f'{name}_res'] = mean, res
        print(name, 'done', flush=True)
    ags = sorted(df['ag'].unique())
    emb = embed(model, alphabet, ags, layer, device, tokens_per_batch=8000)
    L = max(len(a) for a in ags)
    store['ag_mean'] = torch.stack([emb[a].mean(0) for a in ags])
    res = torch.zeros(len(ags), L, d, dtype=torch.float16)
    for i, a in enumerate(ags):
        res[i, :len(a)] = emb[a].half()
    store['ag_res'] = res
    store['ag_len'] = torch.tensor([len(a) for a in ags])
    where = {a: i for i, a in enumerate(ags)}
    store['ag_index'] = torch.tensor([where[a] for a in df['ag']])
    store['model'] = 'esm2_t33_650M_UR50D'
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.save(store, CACHE / 'esm2_650M.pt')
    print({k: tuple(v.shape) for k, v in store.items() if torch.is_tensor(v)})


if __name__ == '__main__':
    main(*sys.argv[1:])
