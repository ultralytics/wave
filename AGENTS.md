# AGENTS.md

Research code for WAVE ([arXiv:1811.05875](https://arxiv.org/abs/1811.05875)): small standalone scripts regressing particle position and time from digitized detector waveform pairs. No package, no tests.

## Core Principles (CRITICAL)

**Less is more. The simplest solution is the best solution.** The action hierarchy for every change: **Delete > Replace > Add**.

1. **Solve at the owner**: Put behavior in the code path that owns or observes it. For fixes, never guard a symptom with a staleness check, initialization flag, skip-first-call branch, or `try/except` around broken logic; relocate the trigger and delete the wrong path. For features, extend the existing owner rather than creating a parallel abstraction.
2. **Search and reuse first**: Search the whole repository before creating a feature, component, helper, workflow, or utility. Reuse or adapt what exists, consolidate in-scope duplication in the shared owner, and delete duplicate paths. Three similar lines beat a helper nobody else calls.
3. **Delete and modify existing code before creating new code**: Bugfixes are net-negative by default unless deletion and relocation are demonstrably impossible. A new file must first prove it cannot fit cleanly in an existing owner.
4. **Keep scope minimal**: Implement only the simplest complete solution. Avoid impossible-state handling, speculative flags, compatibility shims, policy scaffolding, and unrelated cleanup. Tests are out of scope by default — rely on existing coverage and focused validation; only an uncovered, high-risk regression path justifies minimal new test code.
5. **Ship zero-regression, production-ready changes**: Understand what you remove instead of retaining broken code as insurance. Remove unused imports, functions, types, files, and comments; run relevant cleanup checks; and thoroughly debug and validate the changed owner. Do not break existing features or workflows unless the PR intentionally removes them with evidence.

**Review gate:** for every addition, the reviewer decides whether deleting or changing existing code would have fixed the problem instead — if it would, that is a blocking finding. A missing or thin PR description is never itself a finding.

NEVER push to `main`. NEVER force push. Always start work in a new git worktree (`git worktree add`) on a feature branch and open a PR — never edit the primary checkout directly, it may hold in-flight work.

## PR Workflow

After opening a PR:

1. Wait for the automated PR review and auto-format commit from Ultralytics Actions (`format.yml`), then pull and address every finding.
2. Review the full diff in-session against the Core Principles, performance, and the review gate above, then batch the fixes into one commit and push. After each round of bot or human commits, pull and resume the same reviewer on `<last-reviewed-sha>..HEAD` plus anything that delta could have invalidated. Repeat until the local head matches the live head.
3. Hand off or merge only on a clean final pass: one cold full-diff review returning LGTM with no findings, on a head that is still live at merge time.
4. Never fight other commits: Ultralytics Actions pushes auto-format and header commits, and multiple users may work on the same PR. `git pull --rebase` before pushing; never reset or revert commits you did not author.
5. After the PR merges, clean up: remove local worktrees and branches for it, then `git checkout main && git pull`.

## Commands

```bash
python -m pip install -U -r requirements.txt
python train.py --epochs 5000 --var 3 # PyTorch; --var 0=WAVE, 2/3/4=WAVE2/3/4 (other values train nothing)
python train_tf.py                    # TensorFlow 1.x eager mode only; fails on TF 2.x
```

- CI is only `format.yml` (Ultralytics Actions: Ruff, docformatter, Prettier, codespell, lychee) and `cla.yml`; nothing runs the code.
- `data/wavedata25ns.mat` is not in the repo and its download URL (`storage.googleapis.com/ultralytics/wavedata25ns.mat`, fetched with `wget` when missing) now returns 404. For a smoke test, create a synthetic `.mat` with `inputs` (n×512) and `outputs` (n×4) and run `python train.py --epochs 3 --var <n>`; it writes `results/<name>.mat`.

## Where to look

- `train.py`: PyTorch entry point and all four models (`WAVE` tanh MLP; `WAVE2`/`WAVE3`/`WAVE4` reshape the 512 input to two 256-sample waveforms for strided `Conv2d` layers). Uses the first two outputs `[position (mm), time (ns)]`, normalizes `x` per row and `y` per column, splits 70/15/15 without shuffling, trains with Adam, `ReduceLROnPlateau`, and `patienceStopper`.
- `utils/utils.py`: framework-agnostic helpers shared by all scripts (`normalize`, `splitdata`, `shuffledata`, `stdpt`/`stdtf`, `model_info`, `patienceStopper`); `utils/torch_utils.py`: `init_seeds`, `select_device`.
- `train_tf.py`: TensorFlow 1.x port of the same experiment, plots with Plotly.
- `gcp/`: older standalone `wave_pytorch_gcp.py` plus VM setup scripts for cloud sweeps; prefer changing `train.py`.

## Conventions

- Result tables live as trailing comment blocks in the training scripts; update them rather than deleting when numbers change.
- Training scripts stay independent; share code through `utils/`, never by importing one script from another.
