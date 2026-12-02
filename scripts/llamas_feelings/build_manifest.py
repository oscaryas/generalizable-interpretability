"""Write data/results/llamas-feelings/run_manifest.json (provenance for every result file).

Usage: build_manifest.py <upstream_src_dir> <staging_dir> <transient_sidecar_dir>
"""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "data/results/llamas-feelings"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


up, stage, trans = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
caches = []
for side in sorted(stage.glob("*/public/*.json")) + sorted(trans.glob("*/*.json")):
    s = json.loads(side.read_text())
    if "array" not in s:
        continue
    npy = side.with_suffix(".npy")
    caches.append({
        "file": f"{side.parent.parent.name}/public/{npy.name}" if side.parent.name == "public" else f"{side.parent.name}/(transient) {npy.name}",
        "staged": side.parent.name == "public",
        "bytes": npy.stat().st_size if npy.exists() else None,
        "sha256": s.get("sha256"), "model_id": s["model_id"], "revision": s["revision"],
        "dataset": s["dataset"], "split": s["split"], "pooling": s["feature_site"]["pooling"],
        "shape": s["array"]["shape"], "axes": s["array"].get("axes"), "layers": s["array"].get("layers", "all"),
        "dtype": s["array"]["dtype"], "wrapper": s.get("wrapper"),
    })
manifest = {
    "study": "llamas-feelings",
    "paper": "https://arxiv.org/abs/2505.16491",
    "upstream": {"repo": "https://github.com/sisinflab/LLM-SentimentProber",
                 "commit": "705f7148d16b314bdd06595250cff3c9ba9bfcff", "license": "Apache-2.0"},
    "models": {
        "meta-llama/Llama-3.2-1B-Instruct": "9213176726f574b556790deb65791e0c5aa438b6",
        "meta-llama/Llama-3.2-3B-Instruct": "0cb88a4f764b7a12671c53f0838cd831a0843b95",
        "meta-llama/Llama-3.1-8B-Instruct": "0e9e39f249a16976918f6564b8830bc894c89659",
    },
    "datasets_sha256": {p.name: sha(p) for p in sorted((up / "datasets").glob("*.csv"))},
    "environment": {
        "extraction": "Google Colab T4 (compute capability 7.5, 15 GB, 12 GB RAM, 2 vCPU), python 3.12 venv: "
                      "torch 2.6.0+cu124, transformers 4.51.3, accelerate 1.6.0, numpy 2.2.5; upstream dtype rule -> float16; "
                      "8B partly offloaded to disk by upstream device_map='auto'",
        "probes": "Apple M5 (10 cores, 24 GB), python 3.12 venv: scikit-learn 1.6.1, optuna 4.3.0, xgboost 3.0.0, "
                  "lightgbm 4.6.0, torch 2.6.0 (CPU), numpy 2.2.5, scipy 1.18.1; 1 BLAS thread per worker",
        "requirements_pinned": "torch==2.6.0 transformers==4.51.3 datasets==3.5.0 scikit-learn==1.6.1 numpy==2.2.5 pandas==2.2.3 "
                               "matplotlib==3.10.1 optuna==4.3.0 seaborn==0.13.2 xgboost==3.0.0 lightgbm==4.6.0 accelerate==1.6.0 "
                               "nltk==3.9.1 evaluate==0.4.3 sentencepiece==0.2.0 protobuf==5.29.4 tiktoken==0.9.0 "
                               "safetensors==0.5.3 huggingface_hub==0.30.2",
    },
    "wrapper_code": {"path": "scripts/llamas_feelings/", "commit": None,
                     "note": "ignored by .gitignore:28; will be force-added at commit; no wrapper commit exists yet (sidecar wrapper commit field empty)"},
    "execution_differences_vs_upstream_yaml": [
        "extraction batch size 128 (1B) / 96 (3B) / 16 (8B) vs 32; max |activation diff| 0.005 vs batch-32 recompute",
        "fp16 on T4",
        "8B disk offload via upstream device_map=auto; --fast pooling path asserted bit-equal per batch",
        "per-job set_seed(42) in fork pool vs spawned unseeded ProcessPoolExecutor workers",
        "pinned dependency versions"],
    "seed": 42,
    "protocol": {
        "probe": "upstream model_trainer.ModelTrainer.train_and_evaluate: Optuna TPE seed 42, 5 trials, 80/20 split of train "
                 "(random_state 42) for selection, refit on full train, test accuracy",
        "validation_accuracy": "Optuna best_value (accuracy of the selected trial on the 20% validation split)",
        "selection_grid": "logistic regression; 1B all 16 layers x 6 poolings; 3B layers 0,1,2,4,8,12,16,24 x 6 poolings; "
                          "8B layers 0,1,2,4,8,12,16,24 x 5 poolings (no concat)",
        "figure1": "SST-2 last-token; 1B every layer, 3B/8B even layers; probes LR, linear SVM, Gaussian NB, KNN, decision tree, BiLSTM",
    },
    "result_files": {p.name: sha(p) for p in sorted(R.glob("*.csv"))},
    "activation_caches": caches,
    "bucket_target": "hf://buckets/baimamboukar/generalizable-interpretability/llamas-feelings/baseline/<model-key>/public/ (staged locally, not uploaded)",
}
(R / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
print(len(caches), "cache entries")
