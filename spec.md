# Study Replication Spec

How to replicate one probing or steering study in this repository: reproduce
the paper's result on its original model first, then test whether the method
generalizes to other models. The conventions are taken from the existing
studies; `reports/lookback-lens.md` and `reports/political-perspective.md` are
the reference examples of a completed study, `reports/among-us.md` and
`reports/sycophancy.md` of a failed baseline.

## 1. Outcomes kept apart

A replication reports these as separate outcomes and never merges them
(`data/protocols/protocol.json`, `reports/generalization.md`):

| Outcome | Question |
| :--- | :--- |
| Baseline reproducibility | Does the paper's result hold under the paper's model, data, feature site, probe and evaluation? |
| Method portability | Does the same probe family work after retraining on another model's activations? |
| Selection portability | Does a layer/head selection rule fixed *before* looking at the target test data still work? |
| Operating-point portability | Do thresholds frozen on development data hold on the target test data? |
| Frozen-monitor transfer | Do learned source-probe weights work on another model? (Not claimed by current work.) |

Recovering a predictive probe after refitting on a new model does **not** show
that the original layer choice, threshold or monitor transfers.

## 2. Workflow

```
1 Identify ─► 2 Release audit ─► 3 Baseline ─► 4 Verdict ─┬─► 5 Extensions ─► 6 Report + figures ─► 7 Register
                                                          └─ failed/blocked ─► failure taxonomy ─► 6 ─► 7
```

Extensions run only after the baseline is recovered. If the baseline fails,
stop, diagnose, and label any later cross-model run as diagnostic only.

### 2.1 Identify the target

- Pick the study from the shortlist (`data/interp_final_selection.json`,
  `data/probe_replication_queue.csv`).
- Choose the **primary target**: the specific table or figure cells that carry
  the paper's central claim (e.g. "Table 2, predefined spans and sliding
  window 8"). Probe-only scope: steering figures are out of scope unless the
  study is a steering study.
- Transcribe the published numbers into
  `data/results/<study>/baseline_targets.csv` (or `paper_targets.csv`) before
  running anything. Digitized values from plots must be marked as approximate.

### 2.2 Release audit

Vendor the upstream repository into the git-ignored `external/<slug>/` and
record its URL and resolved HEAD commit in `data/vendored_repos.json`, the only
provenance anchor once `.git` is stripped.

> **Caution:** `scripts/vendor_repos.py` processes the whole shortlist, not one
> study. For every checkout that already exists it writes `"commit": null` and
> then overwrites the entire manifest, erasing previously recorded SHAs
> (`scripts/vendor_repos.py:87-119`). Do not re-run it over existing checkouts.
> For a single new study, clone it by hand, take `git rev-parse HEAD`, strip
> `.git`, and append one record to the manifest. Check that the commit is
> non-null and that no other record changed.

#### Source header

*Introduced 27 Nov 2026.* All 25 study reports now open with a `## Sources`
table, placed directly under the title, generated from the registry below.
The 8 non-study files in `reports/` (benchmark, manuscript, pilot and
cross-study notes) have none.

**Registry: `data/upstream_repos.csv`.** This is the single place that
records each study's upstream code. Columns: `study_id`, `report`,
`paper_url`, `code_url`, `commit`, `commit_source`, `inspected_commit`,
`license`, `bucket_prefix`, `notes`. Before the registry, this information was
scattered across `data/vendored_repos.json`,
`data/results/paper-artifacts/study_inventory.csv`, `data/benchmark.json`,
report prose and run metadata in the HF bucket, and those places did not
always agree. Rules:

- **`commit` holds only the commit actually run.** `commit_source` says
  where it came from: the report, or a run's own metadata
  (`upstream_commit`, `source_commit`, `apple_commit`).
- **Snapshots go in `inspected_commit`.** A SHA from a vendored clone or a
  benchmark task pin goes there, never in `commit`, because it may differ
  from what the replication ran. The Sources block shows it as "Inspected
  snapshot … not confirmed as the commit run". This applies to among-us,
  lookback-lens, models-under-pressure and neural-chameleons. It also applies
  when upstream scripts were reimplemented rather than executed
  (verbalizing-assumptions): `commit` stays empty and the report names the
  code that was executed, with its own commit.
- **Never fill a missing commit with today's HEAD.** Leave it empty ("Not
  recorded"). As of 27 Nov 2026, 11 studies have no recorded run commit:
  the four above, plus arithmetic-error-probing, icr-probe,
  implicit-personalization, propositional-probes, sycophancy,
  test-awareness-steering and truthful-representation-flip.
  caught-in-the-act has no confirmed author code. Fill these in when the
  study is next rerun.
- **Don't confuse code commits with model revisions.** A report may list
  both. For example, `63a8b081…` in the LLMs Know report is the Mistral
  model revision; the code commit is `bee3ec57…`.
- **Repos move.** Record the current URL and note the old one (e.g.
  `apple/ml-internal-llms-instruction-following` →
  `apple-aiml-research/…`). Also note archived repos (e.g.
  facebookresearch/verbal_uncertainty_feature_calibration).
- **License** comes from the GitHub API (`spdx_id`). "none stated" means
  the repo has no license file: run the code, but do not redistribute it.
- A new study adds its row here first, then its report's Sources block. When
  a run records a different commit, update the row and the block together.
- `scripts/build_paper_artifacts.py` keeps its own `paper_url` and
  `code_url` per study for the cross-study tables. Keep them identical to
  the registry.
- `data/results/paper-artifacts/manifest.json` hashes every report. After
  editing any report or the build script's study list, run
  `uv run python scripts/build_paper_artifacts.py` and then
  `uv run python scripts/verify_paper_artifacts.py`. The verify step must
  exit 0.

Every report starts with a **Sources** block, so anyone can rerun the
study from the report alone:

| Field | Example |
| :--- | :--- |
| Paper | arXiv / Anthology / OpenReview link and venue |
| Code | `https://github.com/<owner>/<repo>` |
| Commit | full 40-character SHA used for every run (tag too, if one exists) |
| License | e.g. MIT, Apache-2.0, none stated |
| Data / weights | links (OSF, HF, Drive) with SHA-256 of each downloaded file |
| Activation cache | HF bucket paths for every cache used, marked public or private code |
| Run entry points | the exact upstream scripts or notebooks executed |

Never cite a branch name alone: `main` moves, a commit does not.

#### Repository health check

*New requirement (27 Nov 2026).* Existing release audits cover these points
in prose, not as this table.

Before any GPU spend, check the repository against this list. Record each
item as Pass / Partial / Fail with one line of evidence, as a table in the
Release Audit.

| Check | Pass means |
| :--- | :--- |
| Reachable and pinned | Repo is public, not deleted; commit resolves; note if archived |
| License | A license file permits reuse; if none, note that we run but do not redistribute the code |
| Paper-to-code map | Each target table/figure maps to a script, notebook or config in the repo |
| Dependencies | A requirements/lock file exists with versions; list every unpinned package that matters (torch, transformers, scikit-learn, numpy) |
| Model revisions | HF model ids with revisions, or noted as unpinned |
| Data | Datasets, splits, labels and preprocessing code present or downloadable; checksums recorded |
| Released artifacts | Activations, probes, checkpoints, result files; which targets they cover |
| Seeds and determinism | Seeds set in code and matching the paper |
| Code vs. paper | Hyper-parameters, thresholds, signs and layer indexing agree with the paper; list every discrepancy (e.g. a sign flip in steering, quantile vs. fixed thresholds) |
| Known problems | Open/closed GitHub issues mentioning reproduction, bugs or missing files |
| Smoke test | Entry point runs end to end on a tiny subset (CPU if possible) in a clean environment built from the declared dependencies |

A repository is **healthy enough to start** when it is reachable and pinned,
the target maps to code, data is obtainable and the smoke test passes. Any
other Fail is recorded and carried into the verdict's comparability column. A
Fail on any of the four start criteria puts the study on *Blocked* or
*Standby*, with the reason.

Then record, in the report's **Release Audit** section:

- what was released: code, scripts vs. notebooks, data, labels, activations,
  checkpoints, result files;
- what is missing for each target (e.g. features for one table but not
  another);
- pinned and unpinned versions: Python, CUDA, PyTorch, Transformers, NumPy,
  scikit-learn, model revision;
- any change needed to execute it. Changes are minimal (e.g. replacing an
  invalid token, pinning a resolver-broken dependency), made in a hashed copy,
  never in the upstream source, and each one is listed.

### 2.3 Baseline run

- Run the authors' code **unchanged** wherever possible (a wrapper may call
  it). If code must be reconstructed, say so and treat comparability as
  reduced.
- Match the paper's model, data partitions, feature site (layer, head, stream,
  token position, pre/post normalization), probe and hyper-parameters,
  evaluation folds and metric definition.
- Keep every seed the paper fixes. Where results are stochastic, run several
  seeds (e.g. `seed-3407/`, `seed-3408/`, `seed-3409/`) and report mean ± std.
- Distinguish a **released-artifact diagnostic** (re-reading the authors'
  released matrices or features) from an **independent rerun** (recomputing
  from activations or the model). A diagnostic validates artifacts; it is not
  a replication.
- Use `scripts/metrics.py` for AUROC, AUPRC, operating points, frozen
  thresholds, calibration and cluster bootstrap rather than ad-hoc metric code.

### 2.4 Baseline verdict

Compare cell by cell: paper value, replication value, delta. Report mean and
largest absolute delta and name the worst cell.

There is no single numeric tolerance across studies; the verdict is a
judgment stated with its evidence. Existing practice:

- **Replicated** — every primary cell close to the paper (Lookback Lens: mean
  |Δ| 0.0041 AUROC, largest 0.016) and the central claim recovered.
- **Partial / selected condition** — some cells or one setting recovered;
  state exactly which.
- **Failed** — the magnitude misses even if the qualitative trend holds
  (Sycophancy: peaks ~19 pp below the paper, while peak layers matched).
- **Blocked / standby / pending** — cannot be run; give the reason (missing
  outputs, labels, eval texts, unverified release, runtime mismatch).

Also record the **comparability** of each comparison: direct, approximate
digitized curve, released-code path that differs from the paper code,
regenerated stochastic artifacts, or a non-comparable aggregation.

### 2.5 Failure diagnosis (when the baseline is not recovered)

Add a **Failure Taxonomy** table with one row per class, each marked
Passed / Failed / Insufficient with the evidence:

| Class | Checks |
| :--- | :--- |
| Implementation | Released code runs unchanged; caches and checkpoints valid |
| In-domain learning | Probe reaches paper-level scores on its training distribution |
| Cross-dataset generalization | Transfer cells versus the paper |
| Released checkpoint compatibility | Authors' checkpoints score correctly on reconstructed features |
| Specification consistency | Paper, config and released scripts agree (token counts, layers, splits) |
| Artifact completeness | What was not released that would be needed to diagnose further |

Close with an interpretation saying where the failure is concentrated.

### 2.6 Cross-model extension

- Hold fixed everything that is not the model: examples, labels, prompt, probe
  family, hyper-parameters, folds, metric. If the original generations and
  labels exist, teacher-force them through the new models so that changes in
  generated answers do not confound the result.
- When responses must be regenerated on-policy, say so: labels and label
  support change with the model, and some folds can become single-class
  (AUROC undefined; report valid-fold counts).
- The model panel is study-dependent; there is no repository-wide default.
  For example, Lookback Lens used Llama 3.1 8B, Qwen3 8B, Gemma 2 9B, GLM-4 9B
  and Phi-4 14B, while Political Perspective used Qwen3 8B, GLM-4 9B,
  Gemma 2 9B/27B and Phi-4 (no Llama). Prefer overlap with existing panels so
  results are comparable, and record the exact checkpoint and revision.
- Confirmatory holdouts (OLMo-2 32B primary, Mistral-Small-3.1 24B secondary)
  are defined by the frozen `data/protocols/holdout_protocol.json` for the
  studies it names, with pinned revisions. They are not a general addition
  to the panel.
- Map the feature site per architecture and state when it is an analogue
  rather than the paper's exact hook.
- **Selection.** Selecting the best layer or head on test data is an oracle
  maximum: label it *exploratory*. Confirmatory claims need selection inside
  training/development folds, equal search budgets across models (models
  expose different numbers of heads and layers), and thresholds frozen on
  development data and applied once to test.
- Give an extension verdict per model and overall ("generalizes", "transfers
  unevenly", "diagnostic only because the baseline failed").

### 2.7 Data and records

All under `data/results/<study>/`:

| File | Content |
| :--- | :--- |
| `baseline_targets.csv` / `paper_targets.csv` | Published values only |
| `<target>_replication.csv` | Paper value, replication value, delta per cell |
| `<extension>.csv` (e.g. `cross_model_transfer.csv`) | Long format with `group` (Paper / Baseline / Extension), model key, setting, split, metric, value |

Published targets and measured results never share a column without being
labelled. Every result must be traceable to: model id and revision, dataset
partition, response and label provenance, feature site, fitting settings,
seed, metric definition. Prediction files keep row id, label, score and
threshold. A nested run directory carries its own manifest and config. Large
activation caches and scratch outputs stay out of Git (local artifact storage
or the HF bucket).

Compute: GPU runs go through the providers configured in `.env.example`
(Vast.ai, Modal); keep credentials in `.env` only.

#### Activation cache (Hugging Face bucket)

Every activation cache produced for a study from now on is pushed to the shared bucket
`hf://buckets/JinesisAutoInterp/generalizable-interpretability`
(https://huggingface.co/buckets/JinesisAutoInterp/generalizable-interpretability).
That way nobody re-extracts on a GPU what has already been extracted, and
the cache stays available after the machine is gone.

**Which code produces the cache (order of preference):**

1. **Public code.** Activations extracted with the authors' released code
   at the pinned commit, unchanged apart from the minimal execution fixes
   listed in the release audit. This is the default and the one used for
   the baseline.
2. **Private code.** Our own extraction code, used only when the public
   code cannot produce the activations: no extraction script released, it
   does not run, or it does not support the target model (e.g. an
   extension model with a different architecture). Record why the public
   code was not usable. Record what differs from the paper's extraction
   (hook point, pooling, dtype, attention implementation, prompt
   template).

Never mix the two in one comparison without saying so. If both exist for
the same model and data, keep both, under separate prefixes.

**Layout** for new caches (*new convention, 27 Nov 2026*):

```
<study>/
  baseline/<model-key>/<source>/          # source = public | private
    cache/<dataset>[__<split>][__<pooling>]/
      layer_00.npy   layer_00.json        # one array per layer, one sidecar per layer
      layer_01.npy   layer_01.json
      ...
      index.npz      index.json           # row ids/labels shared by every layer file
    probes/<probe-set>/
      <probe-name>.pth  <probe-name>.json # fitted probe weights + sidecar
  extensions/<model-key>/<source>/...     # same structure
```

*(Per-layer files and `.pth` probes added 29 Nov 2026.)* Layer numbers are
zero-padded to two digits and follow `hidden_states[layer]` (0 = embeddings).
Every array is `(examples, hidden)` in the row order of the folder's
`index.npz`. Probe weights go in `.pth` files written with `torch.save`:
a state dict that loads into the matching `torch.nn` module (a linear probe
is `nn.Linear(input_dim, n_out)` with keys `weight` and `bias`; `input_dim` is
the feature width, e.g. 3 × hidden for concatenated poolings). A probe that
is not a torch module (e.g. a kernel SVM or a tree model) is saved as the
fitted object inside the `.pth` (`torch.save({"model": estimator})`), and its
sidecar says so. The probe sidecar names its input cache file, layer,
pooling, fitting config, seed, the selection and test metrics, and its SHA-256.
Reference examples: `verbalizing-assumptions/baseline/llama-3.1-8b-instruct/private/`
(restaged legacy cache, private code) and `llamas-feelings/baseline/<model>/public/`
(public code, extracted directly into this layout).

**Legacy contents.** Apart from the reference examples above, no object in
the bucket follows this layout yet: no other path has a `baseline/` or a
`public|private` segment. Existing studies use
their own naming:

- `<study>/extensions/<model>/...` (Lookback Lens, Political Perspective,
  Beyond Linear Probes, Implicit Personalization);
- other phase names: `activation-cache/`, `probe-validation/`,
  `independent/`, `released/`;
- run-named folders such as `llms-know/llmsknow-ext-<model>-<date>/`,
  `models-under-pressure/<model>-<gpu>-r<n>/` and `verbal-uncertainty/llama-8b/`.

Model-key spellings vary between studies too (e.g. `gemma-2-9b` vs.
`gemma2-9b`). Only 10 legacy cache files have a same-stem JSON sidecar, all
in `lookback-lens/extensions/`, and those sidecars lack revision, source,
commit and hash. Leave legacy files where they are. When reusing one, read
its run's manifest or the study report for provenance instead of assuming
the sidecar schema. A legacy cache with unclear provenance is re-extracted
rather than reused for a baseline claim.

Each cache file (`.npy`, `.pt`, `.npz`, `.safetensors`) and each probe file
(`.pth`) has a JSON sidecar with the same stem. A cache sidecar records:

- `model_id` and `revision` (for a restaged legacy cache whose revision was
  never recorded, `revision: null` plus a `revision_note` saying how the
  weights were identified, e.g. matching shard hashes);
- dataset, split and example count;
- feature site (layer(s), head(s), stream, token position or pooling);
- dtype and attention implementation;
- prompt/response protocol (e.g. teacher-forced released generations, or
  on-policy);
- `source` (`public` or `private`);
- upstream repo URL and commit (public), or our script path and git commit
  (private);
- seed, run time, and the SHA-256 of the cache file.

**Pushing.** Copy or sync only the new run's directory, and preview first:

```bash
hf buckets sync <local_dir> hf://buckets/JinesisAutoInterp/generalizable-interpretability/<study>/<phase>/<model-key>/<source> --dry-run
hf buckets sync <local_dir> hf://buckets/JinesisAutoInterp/generalizable-interpretability/<study>/<phase>/<model-key>/<source>
```

Never pass `--delete` and never sync to the bucket root or a whole study
prefix: other runs live there. Push before the GPU machine is stopped. Then
list the remote path and check that the file sizes match before deleting
anything locally. Reference the bucket paths in the study's result
manifest and the report's Sources block.

**Reuse.** Before extracting, list `<study>/` in the bucket. If a cache with
a matching sidecar (same model revision, data, feature site and source)
exists, download and verify its hash instead of re-extracting.

### 2.8 Report

`reports/<study>.md`, in this order:

1. **Title**, then the `## Sources` table (§2.2), then a **summary**: what
   the paper does and its primary claim.
2. **Evaluation Protocol** — table: venue, model(s), data and sizes, labels,
   probe, features, evaluation, primary target.
3. **Release Audit** — §2.2.
4. **Replication** — paper vs. replication table, deltas, then a bold
   **Verdict** line stating what is and is not covered.
5. **Failure Taxonomy** — only if the baseline failed (§2.5).
6. **Cross-model Extension** — what was held fixed, results table including
   the paper and baseline rows, bold **Extension verdict** with the selection
   caveat.

Figures go to `figures/<study>/` as PNG (plus PDF where used), styled with
`scripts/figstyle.py`, depending on the outcome:

- `paper_vs_replication.png` when comparable baseline measurements exist
  (including a failed baseline);
- `baseline_vs_extensions.png` only when extensions were actually run;
- for a blocked study, no figure; the report states why.

### 2.9 Register the study

- Add or update the row in the `README.md` replication table (status, scope,
  report link).
- Adding the study to the cross-study tables in
  `data/results/paper-artifacts/` (`study_inventory.csv`,
  `baseline_fidelity.csv`, `cross_model_extensions.csv`,
  `evaluation_contracts.csv`, `study_verdicts.csv`) is **not automatic**.
  Both scripts are hard-coded to the current corpus:
  - `scripts/build_paper_artifacts.py` has a fixed `STUDIES` list
    (lines 19ff.), per-study ingestion branches for baselines and extensions,
    and requires exactly 25 studies (line ~1039);
  - `scripts/verify_paper_artifacts.py` expects exactly 25 inventory rows,
    448 baseline rows from 14 studies (spearman_rho rows may lie in [-1, 1]), 68 extension rows from 10 studies and
    12 contracts (lines 82–93).

  To register a study: add its `STUDIES` entry (status, evidence grade,
  activation site, primary gap and so on), add ingestion code for its result
  CSVs, add its evaluation contract, update both scripts' expected counts,
  then rebuild and verify. Until that is done, the study appears only in its
  own report and the README.
- Do not edit `data/protocols/` to reflect new work: those files are a frozen
  historical record.

## 3. Definition of done

- [ ] Primary target transcribed into `baseline_targets.csv` before running
- [ ] Upstream repo vendored with a non-null commit recorded, other manifest records untouched; release audit written
- [ ] Row added to `data/upstream_repos.csv`; report opens with a Sources block from it (paper, repo URL, full commit SHA actually run, license, cache paths, data links with hashes, entry points)
- [ ] Repository health table filled in; smoke test passed before GPU runs
- [ ] Baseline run with authors' code, seeds and protocol; any deviations listed
- [ ] Cell-level paper/replication/delta table and a stated verdict with comparability
- [ ] Failure taxonomy if not recovered; no extension presented as evidence of transfer
- [ ] Extensions hold non-model factors fixed; selection regime labelled exploratory or confirmatory
- [ ] Result CSVs carry full provenance; no large caches committed
- [ ] Activation caches pushed to the HF bucket under `<study>/<phase>/<model>/<public|private>/` with JSON sidecars; private code used only where public code could not produce them, with the reason recorded
- [ ] Report written; figures produced for every outcome that has data (§2.8), omissions explained
- [ ] README table and cross-study artifact tables updated and verified
