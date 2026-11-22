from pathlib import Path
p = Path('domainbed/scripts/train_batched.py'); s = p.read_text()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a)
    s = s.replace(a, b)

rep('''def forward(P, data, rows):
    """rows: [M, B] example indices -> (features [M, B, 256], logits [M, B, 2])."""
    if 'x' in data:                                    # sequential MNIST
        return seqmnist.forward(P, data, rows)
    tok = data['tok'][rows]
''', '''def forward(P, data, rows, tok=None):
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
''')
rep('''        # Class-balanced loss on the current task's batch''', '''        # Masking of stored examples (hparam replay_mask, a fraction; absent or 0 =
        # off, the behaviour of every run before A6). Each time a stored example is
        # replayed, each of its residues (heavy chain, light chain and antigen;
        # tokens 1-19, i.e. not padding and not an alignment gap) is replaced by the
        # padding token 0 with this probability, drawn afresh. Current-task examples
        # and every evaluation (checkpoints, mem_loss, mem_acc) see the full input.
        mask_p = torch.tensor([float(job.hparams.get('replay_mask', 0) or 0) for job in jobs],
                              device=device).view(M, 1, 1)
        any_mask = bool((mask_p > 0).any())
        assert not any_mask or 'x' not in data
        mask_gen = torch.Generator(device=device).manual_seed((group_seed + 2) % (2 ** 31))
        # Class-balanced loss on the current task's batch''')
rep('''                rows = torch.cat([cur_rows, rep_rows.flatten(1)], dim=1)
            ce = -(F.log_softmax(forward(P, data, rows)[1], dim=2) * y1h[rows]).sum(2)
''', '''                rows = torch.cat([cur_rows, rep_rows.flatten(1)], dim=1)
            tok = None
            if n_rep and any_mask:
                tok = data['tok'][rows]                                  # a copy: [M, bs + n_rep * bs, L]
                stored = tok[:, bs:]
                drop = torch.rand(stored.shape, device=device, generator=mask_gen) < mask_p
                drop &= (stored >= 1) & (stored <= 19)
                tok[:, bs:] = stored.masked_fill(drop, 0)
            ce = -(F.log_softmax(forward(P, data, rows, tok)[1], dim=2) * y1h[rows]).sum(2)
''')
p.write_text(s)
