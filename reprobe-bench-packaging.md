# Packaging a Replication for the ReprobeBench Harbor Pipeline

How to turn a study replicated here into a task for Atirath's Harbor pipeline, on the `ati-Initial-Pipeline` branch of `reprobe-bench`. The pipeline is shared across studies. Each study needs only its own spec folder and data that meets what `src/tasks/build.py` expects.

## Files to write

Each study gets one folder, `src/tasks/studies/<study>/`, in `reprobe-bench`. Copy `political-perspective/` or `lookback-lens/` there as a template.

| File | Contents | Source in our replication |
| :-- | :-- | :-- |
| `study.yaml` → `title`, `citation` | Paper title and authors | Report's Sources block |
| `study.yaml` → `environment` | Python version, pinned `uv pip install` lines, CPUs, memory, agent time limit | The run's `pip_freeze`, minus GPU packages (CPU-only torch) |
| `study.yaml` → `data` | Each bucket folder the agent gets: `bucket`, `prefix`, `dest`, a `description` the agent reads, and pinned hashes | The caches under `<study>/baseline/...` in the HF bucket |
| `study.yaml` → `targets` | `name`, `metric`, `tolerance`, and the cells, each with `id`, `description`, `paper` and `ours` | `data/results/<study>/paper_targets.csv` or `baseline_targets.csv`, and the replication CSV |
| `instruction.md` | Two or three paragraphs: which table or figure to reproduce, that activations are already extracted, what is out of scope | Report's primary target |
| `rubric.md` | `- M1: ...` method checks for the LLM judge: feature site, probe type and hyperparameters, splits and seeds, metric, layer selection | Report's Release Audit and its code-vs-paper discrepancies |
| `solution/solve.sh` | Our run, executed on `/workspace/data`, writing `results.json`, `METHODS.md` and `code/` | Our run script with its paths changed |

Two other things are needed, or `build.py` stops:

- the study's entry in `replications/repos.yaml` must have a `paper:` PDF URL as well as `repository` and `commit`;
- `docs/papers/<study>/paper.md` must exist. `make papers` writes it.

## What to adapt

1. **Pin the caches with a manifest.** Our caches have hundreds to thousands of small files each (`layer_NN.json` and `index.npz` per dataset), so listing each file's hash under `files:` is impractical. Use `manifest_sha256` instead. It needs a `MANIFEST.json` in the bucket folder, which only `src/extract/upload.py` writes, and none of our folders has one yet. Run `upload.py`, or just its manifest step, on each folder, then pin the hash it prints.
2. **Give the agent only the inputs the probe needs.** Point `prefix` at the `public/cache/...` folders for the target model and datasets. Leave out extension models and any folder holding fitted probes or results, since those would give the agent the answers.
3. **Make the probe code run on CPU from the cached activations.** The sandbox has no GPU, and the template sets 8 GB of memory. If the authors' entry point extracts activations itself, `instruction.md` must tell the agent to skip extraction and read the cache. Our cache format is not the authors' own, so `solve.sh` usually needs a small loader, and the `data` `description` must explain the format.
4. **Keep the answers out of the repository.** Set `strip_notebook_outputs: true` if the repo has executed notebooks. Also check for committed result files or logs that print the paper's numbers. The build strips only notebook outputs, so anything else has to be removed by hand.
5. **Keep the cells we did not reproduce.** `ours` must be what our run produced, even where it misses the paper; the separate `numeric_paper` and `numeric_ours` scores tell the two apart. Where our solution is a reimplementation rather than the authors' code, say so in `rubric.md` and in the `METHODS.md` that `solve.sh` writes.
6. **Put numbers in the grader's form.** The grader expects fractions, not percentages. Tolerance is set once per study, and a cell can override it. Values read off plots need a looser per-cell tolerance.

## Build and check

```bash
git switch -c ati-Initial-Pipeline origin/ati-Initial-Pipeline
uv sync --group pipeline
make repos
make papers                                          # docs/papers/<study>/paper.md
uv run --group pipeline src/tasks/build.py <study>   # renders tasks/<study>/
make smoke                                           # network whitelist works
make oracle STUDY=<study>                            # numeric_ours should be about 1
make run STUDY=<study> MODEL=openrouter/<vendor>/<model>
```

Harbor needs Docker running and `OPENROUTER_API_KEY` in `.env`. While the agent works it can reach only OpenRouter and PyPI.

## Notes on our studies

| Study | Baseline cache in the bucket | Points to watch |
| :-- | :-- | :-- |
| llamas-feelings | `llamas-feelings/baseline/llama-3.{1-8b,2-1b,2-3b}-instruct/public/` | The early-layer Table 3 cells for 3B and 8B are not reproduced; keep them with our values |
| verbalizing-assumptions | `verbalizing-assumptions/baseline/llama-3.1-8b-instruct/` (mostly under `private/`) | Table A9 comes from our reimplementation, not the authors' code; most of the cache is under `private/`, so check what may be given to the agent |
| truthfulness-spectrum | `truthfulness-spectrum/baseline/llama-8b/public/` | The sycophancy cells differ from the paper |
| emergent-response-planning | `emergent-response-planning/baseline/{llama-3-8B,Qwen2-7B}{,-Instruct}/public/` | Paper values are digitized from figures, so use looser tolerances; it has no `replications/` folder or `repos.yaml` entry in `reprobe-bench` yet |
