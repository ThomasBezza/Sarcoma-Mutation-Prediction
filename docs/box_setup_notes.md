# GPU box — setup notes and known traps

Operational notes for `luad-gpu` (EC2, `ec2-user`). Each item below cost real
hours to diagnose; none is obvious from an error message.

## 1. `HF_TOKEN` in `~/.bashrc` — consolidate to one line

`~/.bashrc` currently holds **four identical `export HF_TOKEN=` lines** (lines
44–47). They all carry the same value, so behaviour is consistent today, but the
duplication is a trap: shell assignment is last-wins, and this file previously
held two real tokens interleaved with two `your_hf_token_here` placeholders, the
last of which won. A perfectly valid token on line 44 therefore read as dead,
and a `grep -m1` extraction disagreed with what an interactive shell resolved.

**On the next token re-mint:** delete every `export HF_TOKEN=` line and add
exactly one. Then verify:

```bash
grep -c '^export HF_TOKEN=' ~/.bashrc   # must print 1
echo "$HF_TOKEN" | cut -c1-6            # must print hf_..., never "your_h"
```

The `cut` check is the one that matters — it confirms the shell resolves a real
token rather than a placeholder. A pre-consolidation backup is at
`~/.bashrc.bak.20260901_032828`.

Note also that the box ran its entire August 181 µm pipeline on an invalid
token. It succeeded only because `~/.cache/slide_encoder.pth` was already
present and `e4e2326f` made the loader fall back to it. "The pipeline produced
results" is not evidence the token works.

## 2. The box cannot reach GitHub

`~/.ssh` holds only `authorized_keys` and `known_hosts` — **no private key** —
so `ssh -T git@github.com` returns `Permission denied (publickey)` and
`git fetch origin` on the private repo fails with
`could not read Username for 'https://github.com'` (no TTY to prompt on).

- **Anonymous HTTPS to public repos works** — that is how `prov-gigapath` was
  cloned. Only the private repo needs credentials.
- **To move commits to the box:** push from a machine that has credentials,
  e.g. `git push box <branch>:refs/heads/incoming` from a laptop with the box as
  a git remote (`git remote add box luad-gpu:luad-project`), then
  `git merge --ff-only incoming` on the box. Pushing directly to a branch that is
  checked out there is rejected; use a temp ref.
- **Results cannot be pushed off the box** until this is fixed. Copy them
  instead, or add a deploy key.

## 3. Use the explicit interpreter, not `python`

The publishable environment is **`gigapath-arian`**, which has `gigapath`
installed as an editable checkout of `3505f87e` plus
`third_party_patches/prov-gigapath-lambda-local-edits.patch`:

```bash
~/miniconda3/envs/gigapath-arian/bin/python scripts/...
```

Plain `python` resolves to the older `gigapath` env, whose `gigapath` is a
non-editable site-packages copy with no git repo — so `package_provenance`
returns `"unknown"` and `load_models` raises before any tile is read. The two
environments are deliberately separate: the old one still backs the August
181 µm artifacts and must not be mutated.

## 4. `nystrom-attention==0.0.14` exactly

TransMIL imports it (`mil_models.py:298`). Any other version is demoted from the
publishable profile at `train_mil.py:1028`, so TransMIL would run, produce
results, and be silently dropped from `completed_methods` — after which
`analyze_results.py` fails its all-eight-methods gate with no indication of the
cause. Install with `--no-deps` so pip cannot move torch or numpy.

## 5. Slides live in the old layout

`--slides data/raw/tcga_luad_wsi` is required; the pipeline default
`data/slides` does not exist on the box. The 471 `.svs` files are flat in that
directory, which is the layout `preflight_slides` expects.

## 6. Diagnostic runs need their directories created first

`train_classical.py` contains no `mkdir`. The primary run's directories come
from `create_run.py`, but a diagnostic profile's namespace
(`diagnostics/<descriptor>/{oof,models,logs,attention}`) is assumed to exist and
is never created, so `joblib.dump` fails on the first fold checkpoint. This
affects **any** diagnostic profile — `--fold-scheme site`, `--train-positives`,
`--shuffle-seed`. Create the directories first, or fix the script.

## 7. Two code-state locks, not one

Training scripts require `HEAD` to equal **both** the run manifest's commit
(`train_classical.py:675`) and the **extraction provenance's** commit (`:697`).
The second pins the commit that produced the embeddings. Committing anything
mid-analysis — even a one-line fix — breaks both, and the extraction record
attests a ~19-hour artifact. Land code changes before `create_run`, or work
around the guard without moving `HEAD` (see Amendment 3 in
`docs/prereg_coordinate_shuffle.md` for one such case).

## 8. Bag metadata and `weights_only=True`

`torch.__version__` is a `TorchVersion` object. It was written into every bag's
metadata while every consumer loads bags with `weights_only=True`, which refuses
to unpickle it — so `train_mil.py` would have failed on its first bag *after* a
full extraction, and `--resume` was unusable. Fixed at `ae2e3611`: the write site
stores `str(...)`, and an `add_safe_globals([TorchVersion])` allowlist keeps bags
written before the fix (including the August 181 µm set) readable.
