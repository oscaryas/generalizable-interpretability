"""Driver for the Emergent Response Planning replication on a GPU machine.

Runs the authors' unmodified scripts (generation -> labels -> features -> probes) through
erp_compat.py, one model at a time.  Layout on the machine (ERP_ROOT, default /workspace/erp):

  $ERP_ROOT/upstream/            copy of niconi19/Emergent-Response-Planning-in-LLMs @ f3c8dbf
                                 (config.yaml model paths filled in by `setup-config`)
  $ERP_ROOT/models/<key>         symlink to the HF snapshot; the directory name carries
                                 "Instruct" for chat models because upstream detects chat
                                 models from the path name
  $ERP_ROOT/venv-base, venv-ext  python environments (see setup_env.sh)
  $ERP_ROOT/logs/

Subcommands
  setup-config               write model paths/hidden sizes into upstream/config.yaml
  download <key>...          snapshot_download at the pinned revision + symlink
  prepare <key> [ds...]      responses (vLLM, greedy) -> labels (balanced, seed 77) -> features
  probe <key> [--seeds ..] [--jobs N] [--only in|cross]
  status
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("ERP_ROOT", "/root/erp"))
UP = ROOT / "upstream"
COMPAT = Path(__file__).resolve().parent / "erp_compat.py"

MODELS = {
    # key (upstream naming): hf id, revision, env, hidden, layers, extract batch size
    "llama-3-8B-Instruct": ("meta-llama/Meta-Llama-3-8B-Instruct", "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2", "base", 4096, 32, 8),
    "llama-3-8B": ("meta-llama/Meta-Llama-3-8B", "8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920", "base", 4096, 32, 8),
    "Qwen2-7B-Instruct": ("Qwen/Qwen2-7B-Instruct", "f2826a00ceef68f0f2b946d945ecc0477ce4450c", "base", 3584, 28, 8),
    "Qwen2-7B": ("Qwen/Qwen2-7B", "453ed1575b739b5b03ce3758b23befdb0967f40e", "base", 3584, 28, 8),
    "Qwen3-8B-Instruct": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218", "ext", 4096, 36, 8),
    "Qwen3-8B-Base": ("Qwen/Qwen3-8B-Base", "49e3418fbbbca6ecbdf9608b4d22e5a407081db4", "ext", 4096, 36, 8),
    # Gemma 4: batch 1 for features (left padding without position ids makes Gemma features
    # depend on batch-mates; measured in the Verbalizing Assumptions run).
    "gemma-4-12B-Instruct": ("google/gemma-4-12B-it", "43c9d014b231474fa7212dbb48a762566c2b255d", "ext", 3840, 48, 1),
    "gemma-4-12B": ("google/gemma-4-12B", "1a2c7729392586f5ecddae8807ee2ef741eabb9a", "ext", 3840, 48, 1),
}

# (train dataset, cross-dataset test set, upstream template)
TASKS = [
    ("stingning/ultrachat", "tatsu-lab/alpaca_eval", "token_length"),
    ("openai/gsm8k", "lighteval/MATH", "cot_reasoning"),
    ("roneneldan/TinyStories", "Ximing/ROCStories", "story_continuation"),
    ("tau/commonsense_qa", "allenai/social_i_qa", "multiple_choice_selection"),
    ("openlifescienceai/medmcqa", "allenai/ai2_arc-Challenge", "multiple_choice"),
    ("amydeng2000/CREAK", "fever/fever", "truthfulness"),
]
DATASETS = [(ds, tmpl) for tr, te, tmpl in TASKS for ds in (tr, te)]
PREFIX = "augmented_balanced_"
SEEDS = [98, 99, 100]
AUG_SEED = 77


def py(key: str) -> str:
    return str(ROOT / f"venv-{MODELS[key][2]}" / "bin" / "python")


def run(key: str, script: str, args: list[str], log: str, env_extra: dict | None = None) -> int:
    (ROOT / "logs" / key).mkdir(parents=True, exist_ok=True)
    logf = ROOT / "logs" / key / f"{log}.log"
    env = {**os.environ, "WANDB_MODE": "disabled", "TOKENIZERS_PARALLELISM": "false", **(env_extra or {})}
    cmd = [py(key), str(COMPAT), script, *args]
    t0 = time.time()
    with open(logf, "a") as f:
        f.write(f"\n### {time.ctime()} {' '.join(cmd)}\n")
        f.flush()
        rc = subprocess.call(cmd, cwd=UP, stdout=f, stderr=subprocess.STDOUT, env=env)
        f.write(f"### rc={rc} elapsed={time.time()-t0:.0f}s\n")
    print(f"[{key}] {log}: rc={rc} {time.time()-t0:.0f}s", flush=True)
    return rc


def setup_config() -> None:
    import yaml

    cfg_path = UP / "config.yaml"
    cfg = yaml.safe_load(open(cfg_path))
    for key, (_, _, _, hidden, _, _) in MODELS.items():
        cfg["model_path"][key] = str(ROOT / "models" / key)
        cfg["hidden_size"][key] = hidden
    yaml.safe_dump(cfg, open(cfg_path, "w"), sort_keys=False, allow_unicode=True, width=10_000)
    print("config.yaml updated")


def download(keys: list[str]) -> None:
    from huggingface_hub import snapshot_download

    (ROOT / "models").mkdir(parents=True, exist_ok=True)
    for key in keys:
        hf_id, rev = MODELS[key][:2]
        path = snapshot_download(hf_id, revision=rev, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja", "tokenizer*"])
        link = ROOT / "models" / key
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(path)
        print(f"{key} -> {path}")


def ds_ok(key: str, ds: str, tmpl: str, stage: str) -> bool:
    name = ds.split("/")[-1]
    p = {
        "responses": UP / f"data/responses/{name}/{tmpl}_{key}_responses.pkl",
        "labels": UP / f"data/labeled_responses/{name}/{PREFIX}{tmpl}_{key}_labeled_responses.pkl",
        "features": UP / f"data/features/{name}/{PREFIX}{tmpl}_{key}_layer_wise.pt",
    }[stage]
    return p.exists()


def prepare(key: str, only: list[str]) -> None:
    bs = MODELS[key][5]
    # ERP_STAGES (default all three) lets stream_pipeline.sh run generation and
    # labels+features as separate, overlapping workers.
    stages = set(os.environ.get("ERP_STAGES", "responses,labels,features").split(","))
    for ds, tmpl in DATASETS:
        if only and ds not in only and ds.split("/")[-1] not in only:
            continue
        name = ds.split("/")[-1]
        if "responses" in stages and (not ds_ok(key, ds, tmpl, "responses") or os.environ.get("ERP_MAX_N")):
            run(key, "get_responses.py", [
                "--model_name", key, "--dataset_name", ds, "--prompt_template_type", tmpl,
                "--in_data_prefix", "", "--out_data_prefix", "", "--use_sampling", "False",
                "--num_samples", "1", "--check_already_responded", "True", "--use_vllm", "True", "--lora_path", "",
            ], f"responses_{name}")
        if "labels" in stages and (not ds_ok(key, ds, tmpl, "labels") or os.environ.get("ERP_MAX_N")):
            run(key, "add_labels.py", [
                "--model_name", key, "--dataset_name", ds, "--prompt_template_type", tmpl,
                "--in_data_prefix", "", "--out_data_prefix", PREFIX,
                "--augmentation_type", "balanced", "--seed", str(AUG_SEED),
            ], f"labels_{name}")
        if "features" in stages and (not ds_ok(key, ds, tmpl, "features") or os.environ.get("ERP_MAX_N")):
            run(key, "get_hidden_representations.py", [
                "--model_name", key, "--activation_model_name", "", "--dataset_name", ds,
                "--prompt_template_type", tmpl, "--in_data_prefix", PREFIX, "--out_data_prefix", PREFIX,
                "--batch_size", str(bs), "--overwrite", "",
            ], f"features_{name}")
    missing = incomplete(key)
    if missing:  # a failed step (e.g. vLLM could not start): no prepared_ marker, re-run later
        print(f"[{key}] prepare incomplete: {missing}", flush=True)
        sys.exit(1)


def incomplete(key: str) -> list[str]:
    return [ds.split("/")[-1] for ds, tmpl in DATASETS if not ds_ok(key, ds, tmpl, "features")]


def probe_job(key: str, train: str, test: str, tmpl: str, seed: int) -> int:
    tag = f"probe_{train.split('/')[-1]}_to_{test.split('/')[-1]}_s{seed}"
    tr_n, te_n = train.split('/')[-1], test.split('/')[-1]
    res = UP / "data/results" / (tr_n if tr_n == te_n else f"{tr_n}_{te_n}") / str(seed) / f"{PREFIX}{tmpl}_{key}_results.json"
    if res.exists():  # finished in an earlier run
        print(f"[{key}] {tag}: results exist, skipped", flush=True)
        return 0
    return run(key, "test_probing.py", [
        "--model_name", key, "--activation_model_name", "",
        "--train_dataset_name", train, "--test_dataset_name", test,
        "--in_train_data_prefix", PREFIX, "--in_test_data_prefix", PREFIX, "--out_data_prefix", PREFIX,
        "--prompt_template_type", tmpl, "--probe_type", "MLPRegressor", "--seed", str(seed),
        "--shuffle_activations", "False", "--randomize_labels", "False", "--process_step", "-1",
        "--retrain_if_state_exists", "False", "--non_trained_probes", "False",
    ], tag)


def probe(key: str, seeds: list[int], jobs: int, only: str | None, tasks: list[str] | None = None) -> None:
    sel = [x for x in TASKS if not tasks or x[2] in tasks]
    phases = []
    if only in (None, "in"):
        phases.append([(tr, tr, t, s) for tr, te, t in sel for s in seeds])
    if only in (None, "cross"):
        # cross-dataset runs load the probe states saved by the in-dataset run of the same seed
        phases.append([(tr, te, t, s) for tr, te, t in sel for s in seeds])
    failed = 0
    for jobs_list in phases:
        with cf.ThreadPoolExecutor(jobs) as ex:
            futs = [ex.submit(probe_job, key, *j) for j in jobs_list]
            rcs = [f.result() for f in futs]
        if any(rcs):
            failed += sum(1 for r in rcs if r)
            print(f"[{key}] {sum(1 for r in rcs if r)} probe jobs failed", flush=True)
    if failed:  # non-zero exit keeps probe_loop.sh from marking the model probed (upload_watch would clean up)
        sys.exit(1)


def status() -> None:
    for key in MODELS:
        row = []
        for ds, tmpl in DATASETS:
            s = "".join("RLF"[i] if ds_ok(key, ds, tmpl, st) else "." for i, st in enumerate(["responses", "labels", "features"]))
            row.append(f"{ds.split('/')[-1][:8]}:{s}")
        res = list((UP / "data/results").rglob(f"*_{key}_results.json")) if (UP / "data/results").exists() else []
        print(key, " ".join(row), f"results={len(res)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup-config")
    d = sub.add_parser("download"); d.add_argument("keys", nargs="+")
    p = sub.add_parser("prepare"); p.add_argument("key"); p.add_argument("only", nargs="*")
    q = sub.add_parser("probe"); q.add_argument("key"); q.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    q.add_argument("--jobs", type=int, default=4); q.add_argument("--only", choices=["in", "cross"])
    q.add_argument("--tasks", nargs="+", help="upstream template names, e.g. token_length cot_reasoning")
    h = sub.add_parser("has"); h.add_argument("key"); h.add_argument("stage", choices=["responses", "labels", "features"]); h.add_argument("names", nargs="+")
    sub.add_parser("status")
    c = sub.add_parser("check"); c.add_argument("key")
    a = ap.parse_args()
    if a.cmd == "setup-config":
        setup_config()
    elif a.cmd == "download":
        download(a.keys)
    elif a.cmd == "prepare":
        prepare(a.key, a.only)
    elif a.cmd == "check":
        m = incomplete(a.key)
        print(f"{a.key}: missing {m}" if m else f"{a.key}: complete", flush=True)
        sys.exit(1 if m else 0)
    elif a.cmd == "probe":
        probe(a.key, a.seeds, a.jobs, a.only, a.tasks)
    elif a.cmd == "has":  # exit 0 iff the stage's file exists for every named dataset
        tm = {ds.split("/")[-1]: (ds, t) for ds, t in DATASETS}
        sys.exit(0 if all(ds_ok(a.key, *tm[n], a.stage) for n in a.names) else 1)
    else:
        status()


if __name__ == "__main__":
    main()
