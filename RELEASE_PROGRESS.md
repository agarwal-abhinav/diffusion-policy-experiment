# IROS Public Release — Progress & Handoff

> **For Claude/whoever continues this on another machine:** this file is the source of truth
> for the public-release packaging effort. It lives on the `release/iros` branch and travels
> with `git pull`. (The original author's local Claude `memory/` does NOT travel between machines —
> this doc replaces it for cross-machine continuity.)
>
> **Delete this file (and `.release/`) before the final publish squash — it is release scaffolding,
> not part of the public repo.**

## Goal
Package the diffusion-policy code for a public IROS release. Scope = only `config/iros` configs
and the code they reach. Deliverable = ONE public "umbrella" repo (training + all eval vendored in),
created with CLEAN git history, data/checkpoints hosted externally.

## Hard constraints (from the author)
1. **Never touch `main`.** All work on branch `release/iros` (in each of the 3 repos).
2. **No git history exposed.** The 3 private source repos stay private. The public repo is built by
   squashing `release/iros` into a single fresh commit and pushing to a BRAND-NEW public repo.
3. Latest code is on origin (GitHub) — `git pull` before working.
4. **No submodules of the originals** (would expose private history). Eval code is VENDORED in.

## The three source repos (all private, github.com/agarwal-abhinav, all on `main`)
| Repo | Role | Eval env |
|---|---|---|
| `diffusion-policy-experiment` (this) | training + robomimic square/lift/long_square eval | `env_robodiff` (robomimic 0.2) |
| `drake_learning_tasks` | long_context_planar_pushing eval | its own conda env (vendor its env file) |
| `diffusion_experiments` (grasping) | long_context_grasping eval | same as training env (`online_iris`) |

## Locked decisions
- Delivery: **one umbrella repo, eval vendored in**.
- Data/checkpoint hosting: **decide later**; build `download.py` + `manifest.yaml` (names→URLs) now,
  gitignore `data/`.
- Aloha + hardware (block/marshmallow): **keep configs, TRAIN-ONLY**; document that eval isn't packaged.
- Data-generation/conversion code: **dropped** (ship prebuilt zarr only).
- Utils: **keep all `diffusion_policy/common/*`**; dropped `real_world/` + `shared_memory/`.

## Plan & status
- [x] **Phase 0** — pull all 3 repos; create `release/iros` on this repo.
- [x] **Phase 1** — AST import-trace from `train.py` + 19 config/iros `_target_` seeds + eval entry
      points. Result: 60 keep / 160 unreached of 220 `diffusion_policy/` files. Tracer saved at
      `.release/trace_imports.py`.
- [x] **Phase 2** — prune. Committed (see `git log release/iros`). Removed 207 files
      (150 `diffusion_policy/` + 57 root dev artifacts/dangling tooling). 0 dangling imports remain.
      Rescued per decisions: all `common/*`, `env/aloha`, `env/robomimic`.
- [ ] **Phase 2b (OPEN DECISION)** — ambiguous root files NOT yet touched, need author call:
      analysis tools (`checkpoint_metrics*.py`, `find_best_checkpoints.py`, `multirun_metrics.py`,
      `scripts/find_best_*`), launchers (`ray_*.py`, `sweep_train.py`, `submit_trainings.py`),
      the ~14 `submit_*.sh` (keep 1 train + 1 eval example?), `transfer_checkpoints.py`,
      `vid_image_creator.py`, machine-sync `*_to_*.sh`, `example_variable_length_batch.py`,
      dev READMEs (`ATTENTION_ARCHITECTURE_README.md`, `FIXED_ATTENTION_MODEL_SUMMARY.md`),
      remaining `experiments/`, `tests/`, `media/`, `outputs/`.
- [ ] **Phase 3** — vendor eval code: `eval/long_context_pushing/` ← drake_learning_tasks,
      `eval/grasping/` ← diffusion_experiments, `eval/robomimic/` already in-repo,
      `eval/planar_pushing/` = README pointer to the external public package. (Make `release/iros`
      branches in drake + grasping repos first; vendor from their cleaned trees.)
- [ ] **Phase 4** — environments:
      - `env_train.yml` — **BLOCKED ON AUTHOR**: run on cluster
        `conda activate online_iris && conda env export --no-builds > env_train.yml`.
        This is the critical-path deliverable; "download & train" is impossible without it.
      - `env_robodiff.yml` — rename existing `conda_environment.yaml` (robomimic 0.2, square/lift eval).
      - vendor drake's conda env file.
      - Document the robomimic version split (train rmm3 → eval rmm2; same ckpt loads via try/except
        shim in policy files).
- [ ] **Phase 5** — docs: README with task→train→eval routing table + per-task quickstarts;
      `data/` gitignored + stub; `download.py` + `manifest.yaml`; `CITATION.cff`; keep `LICENSE`.
- [ ] **Phase 6** — publish: squash `release/iros` → single clean commit → push to NEW public repo.
      Delete this file + `.release/` first.

## How to resume (on any machine)
1. `cd` into this repo, `git fetch && git checkout release/iros && git pull`.
2. Read this file + `git log --oneline main..release/iros` to see what's done.
3. Re-run the trace if needed:
   `grep -rhoE "_target_: diffusion_policy\.[A-Za-z0-9_.]+" config/iros --include=*.yaml | sed 's/_target_: //' | sort -u | python3 .release/trace_imports.py`
4. Continue from the first unchecked phase above.

## Open questions parked for the author
- Phase 2b ambiguous root files (above).
- Data host choice (Zenodo / HF / bucket) + total GB → fills `manifest.yaml`.
- Aloha/hardware: confirm "train-only, no eval packaged" wording is acceptable in the README.
