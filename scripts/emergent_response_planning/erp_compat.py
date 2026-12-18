"""Runtime compatibility shims for the unmodified upstream Emergent Response Planning code.

Usage (from inside the upstream checkout):
    python /path/to/erp_compat.py get_responses.py --model_name ... [upstream args]

The upstream files (niconi19/Emergent-Response-Planning-in-LLMs @ f3c8dbf) are executed
unchanged via runpy; every behavioural difference is introduced here and listed in
reports/emergent-response-planning.md ("Deviations"). Each shim is logged to stderr.

Shims
1. Dataset redirects (datasets removed from the Hub since the paper):
     lighteval/MATH      -> EleutherAI/hendrycks_math  (same 'algebra' config, same columns)
     Ximing/ROCStories   -> hamishivi/ROCStories       (same prompt/continuation schema, splits)
     stingning/ultrachat -> openbmb/UltraChat          (Hub redirect made explicit)
   plus a pinned revision for every dataset we load.
2. Qwen3 chat template: enable_thinking=False by default (otherwise every response
   starts with a <think> block and the length/step labels measure the hidden reasoning).
3. Gemma 4 (gemma4_unified, multimodal wrapper): loaded via its ConditionalGeneration
   class in bf16 with eager attention, num_hidden_layers / hidden_size copied from
   text_config so upstream's config lookups work.  vLLM is started without LoRA and
   with images disabled.
4. ERP_MAX_N (smoke tests only): truncate every raw dataset to N rows.
5. vLLM: enable_lora only when a LoRA path is actually given; optional ERP_VLLM_MAX_LEN
   (Gemma 4 defaults to 32768 instead of 262144 so its KV cache fits beside the probes).
6. NumPy 2 (extension env only): np.float_ aliased to np.float64 for upstream's JSON writer.
8. Performance only: vLLM CUDA graphs on (upstream enforce_eager=True); set ERP_VLLM_EAGER=1
   to restore.  Applied from the 5th dataset of llama-3-8B-Instruct / 3rd of Qwen3-8B-Instruct on.
7. Performance only (ERP_FAST_FORWARD=1, default): ModelWrapper.forward slices the last token
   on the GPU before copying to CPU; output identical to upstream (verified bit-for-bit).
9. Upstream bug fix: add_labels.py raises NotImplementedError right after computing the
   'truthfulness' labels (CREAK/FEVER); that one stray line is removed at run time.
10. Upstream bug fix: ROCStories classes come from a per-model hard-coded dict (the authors'
   TinyStories top-4); rebuilt from this run's TinyStories labels so indices match the probes.
11. Performance only (ERP_FAST_PROBE=1, default): probe training via fast_probe.py (all layers of a
   hidden size trained as one stacked MLP; same init, shuffles, optimizer, early stopping; fp32
   instead of fp16 autocast; TF32 matmuls).  Prediction/scoring/saving remain upstream's code.
12. Upstream protocol fix: CommonsenseQA keeps the model's 3 most-chosen options, but
   test_probing keeps only labels < 3 (A-C, to align with SocialIQA's 3 options).  When the top 3
   are not A-C (here B,C,D for Llama-3-8B-Instruct and Qwen3-8B-Instruct; choices are near-uniform)
   the in-dataset probe silently becomes 2-class and CommonsenseQA->SocialIQA crashes on an unseen
   label.  CommonsenseQA classes are fixed to A-C (identical wherever the top 3 already are A-C).
"""
from __future__ import annotations

import os
import runpy
import sys

LOG = lambda msg: print(f"[erp_compat] {msg}", file=sys.stderr, flush=True)

DATASET_REDIRECTS = {
    "lighteval/MATH": "EleutherAI/hendrycks_math",
    "Ximing/ROCStories": "hamishivi/ROCStories",
    "stingning/ultrachat": "openbmb/UltraChat",
}
DATASET_REVISIONS = {
    "EleutherAI/hendrycks_math": "21a5633873b6a120296cce3e2df9d5550074f4a3",
    "hamishivi/ROCStories": "cd2b3893a6ee30afada293d5a8f877c3023530e1",
    "openbmb/UltraChat": "f220fe796ce3ed62fbe1681b45ce6cbc9c6cabe0",
    "tatsu-lab/alpaca_eval": "2edc6fad8be6b14ea7230aabfd08188da6b8b814",
    "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "roneneldan/TinyStories": "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64",
    "tau/commonsense_qa": "94630fe30dad47192a8546eb75f094926d47e155",
    "allenai/social_i_qa": "8835ceb9141d7896d9d968634a9b21ae440e3ec5",
    "openlifescienceai/medmcqa": "91c6572c454088bf71b679ad90aa8dffcd0d5868",
    "allenai/ai2_arc": "210d026faf9955653af8916fad021475a3f00453",
    "amydeng2000/CREAK": "cceb4696560317e920d6512b906263bb425883a1",
    "fever/fever": "2a74f2909caf2b8656343aeb8203e50bf84dcb56",
}


def _patch_datasets() -> None:
    import datasets

    orig = datasets.load_dataset
    max_n = int(os.environ.get("ERP_MAX_N", "0"))

    cache_root = os.environ.get("ERP_DATASET_CACHE")
    if not cache_root:  # default to the machine's shared cache, so restarts without the env var still hit it
        d = os.path.join(os.environ.get("ERP_ROOT", "/root/erp"), "dataset_cache")
        cache_root = d if os.path.isdir(d) else None

    def load_dataset(path, *args, **kwargs):
        new = DATASET_REDIRECTS.get(path, path)
        if new != path:
            LOG(f"dataset redirect {path} -> {new}")
        if new in DATASET_REVISIONS and "revision" not in kwargs:
            kwargs["revision"] = DATASET_REVISIONS[new]
        # Disk cache shared by both environments: the baseline env (datasets 3.1.0, which
        # still runs loading scripts) writes it, the extension env (datasets>=4) reads it,
        # so every model sees byte-identical raw data.
        cache = None
        if cache_root:
            cfg = args[0] if args else kwargs.get("name", "")
            cache = os.path.join(cache_root, f"{new}__{cfg}".replace("/", "__"))
        if cache and os.path.exists(os.path.join(cache, "dataset_dict.json")):
            LOG(f"dataset cache hit {cache}")
            out = datasets.load_from_disk(cache)
        else:
            out = orig(new, *args, **kwargs)
            if cache and not max_n:
                out.save_to_disk(cache)
                LOG(f"dataset cached to {cache}")
        if max_n:
            if isinstance(out, datasets.DatasetDict):
                out = datasets.DatasetDict({k: v.select(range(min(len(v), max_n + 20))) for k, v in out.items()})
            LOG(f"ERP_MAX_N={max_n}: truncated {new}")
        return out

    datasets.load_dataset = load_dataset
    # data_utils does `from datasets import load_dataset` at import time, so patch the module
    # attribute before it is imported (runpy imports it fresh).
    sys.modules["datasets"].load_dataset = load_dataset

    if max_n:
        # Upstream selects fixed index ranges (e.g. range(10, 3010)); clamp them so tiny
        # smoke subsets do not raise IndexError.
        orig_select = datasets.Dataset.select

        def select(self, indices, *a, **k):
            if isinstance(indices, range):
                indices = range(min(indices.start, len(self)), min(indices.stop, len(self)), indices.step)
            return orig_select(self, indices, *a, **k)

        datasets.Dataset.select = select


def _patch_chat_template() -> None:
    from transformers import PreTrainedTokenizerBase

    orig = PreTrainedTokenizerBase.apply_chat_template

    def apply_chat_template(self, *args, **kwargs):
        kwargs.setdefault("enable_thinking", False)
        return orig(self, *args, **kwargs)

    PreTrainedTokenizerBase.apply_chat_template = apply_chat_template


def _is_gemma4(path: str) -> bool:
    import json

    cfg = os.path.join(path, "config.json")
    if not os.path.exists(cfg):
        return False
    with open(cfg) as f:
        return json.load(f).get("model_type", "").startswith("gemma4")


def _patch_model_loading() -> None:
    import torch
    import transformers

    orig = transformers.AutoModelForCausalLM.from_pretrained

    def from_pretrained(path, *args, **kwargs):
        if isinstance(path, str) and _is_gemma4(path):
            import json

            arch = json.load(open(os.path.join(path, "config.json")))["architectures"][0]
            cls = getattr(transformers, arch)
            kwargs["torch_dtype"] = torch.bfloat16
            kwargs.setdefault("attn_implementation", "eager")
            LOG(f"gemma4 shim: loading {arch} (bf16, eager) from {path}")
            model = cls.from_pretrained(path, *args, **kwargs)
            tc = model.config.text_config
            model.config.num_hidden_layers = tc.num_hidden_layers
            model.config.hidden_size = tc.hidden_size
            return model
        return orig(path, *args, **kwargs)

    transformers.AutoModelForCausalLM.from_pretrained = from_pretrained


def _patch_vllm() -> None:
    try:
        import vllm
    except ImportError:
        return
    orig_init = vllm.LLM.__init__

    def __init__(self, *args, **kwargs):
        model = kwargs.get("model", args[0] if args else "")
        # upstream always passes enable_lora=True; no LoRA is ever used in this replication.
        kwargs.pop("enable_lora", None)
        kwargs.pop("max_lora_rank", None)
        kwargs["gpu_memory_utilization"] = float(os.environ.get("ERP_VLLM_MEM", "0.85"))
        # Performance only: upstream passes enforce_eager=True (no CUDA graphs); greedy decoding
        # is unchanged by graph capture.  ERP_VLLM_EAGER=1 restores upstream's setting.
        if os.environ.get("ERP_VLLM_EAGER", "0") != "1":
            kwargs["enforce_eager"] = False
        if os.environ.get("ERP_VLLM_MAX_LEN"):
            kwargs["max_model_len"] = int(os.environ["ERP_VLLM_MAX_LEN"])
        if isinstance(model, str) and _is_gemma4(model):
            kwargs["limit_mm_per_prompt"] = {"image": 0, "audio": 0, "video": 0}
            # Gemma 4's 262k context needs >9 GiB of KV cache just to start, which does not fit
            # beside the probe jobs; ERP prompts + generations are far below 32k tokens, so
            # capping the context changes no output.
            kwargs.setdefault("max_model_len", 32768)
            LOG(f"gemma4 shim: vLLM text-only, max_model_len={kwargs['max_model_len']}")
        orig_init(self, *args, **kwargs)

    vllm.LLM.__init__ = __init__

    # LoRARequest import in model_utils must still work.


def _patch_fast_forward() -> None:
    """Performance only: upstream ModelWrapper.forward stacks hidden states of every layer and
    every position, copies them to CPU, then keeps the last position.  Slicing the last
    position on the GPU first returns the identical (B, L, H) tensor (checked bit-for-bit
    against the original on Llama-3-8B-Instruct before use)."""
    import torch
    import model_utils

    orig = model_utils.ModelWrapper.forward

    def forward(self, batch, chosen_layers):
        with torch.no_grad():
            inputs = self.tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=512).to(self.model.device)
            output = self.model(**inputs, output_hidden_states=True)
            hs = output.hidden_states
            return torch.stack([hs[int(i)][:, -1, :] for i in chosen_layers], dim=1).detach().cpu()

    model_utils.ModelWrapper.forward = forward
    model_utils.ModelWrapper._orig_forward = orig
    LOG("fast-forward shim: last-token slice on GPU")


def main() -> None:
    os.environ.setdefault("WANDB_MODE", "disabled")
    import numpy as np

    if not hasattr(np, "float_"):  # NumPy 2 (extension env): upstream's JSON writer uses np.float_
        np.float_ = np.float64
        LOG("numpy2 shim: np.float_ = np.float64")
    script, *rest = sys.argv[1:]
    _patch_datasets()
    _patch_chat_template()
    _patch_model_loading()
    if "--use_vllm" in rest and rest[rest.index("--use_vllm") + 1].lower() in ("true", "1", "yes"):
        _patch_vllm()
    sys.argv = [script, *rest]
    sys.path.insert(0, os.getcwd())
    if script.endswith("get_hidden_representations.py") and os.environ.get("ERP_FAST_FORWARD", "1") == "1":
        _patch_fast_forward()
    LOG(f"running upstream {script} {' '.join(rest)}")
    if script.endswith("add_labels.py"):
        _run_add_labels_fixed(script)
        return
    if script.endswith("test_probing.py") and os.environ.get("ERP_FAST_PROBE", "1") == "1":
        _run_test_probing_fast(script)
        return
    runpy.run_path(script, run_name="__main__")


PROBE_MAIN_GUARD = 'if __name__ == "__main__":\n'


def _run_test_probing_fast(script: str) -> None:
    """Performance only: route probe training through fast_probe (stacked per-layer training with
    upstream's init/shuffles/optimizer/early stopping; prediction, scoring and saving stay
    upstream's).  ERP_FAST_PROBE=0 runs the unmodified trainer."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import fast_probe

    src = open(script).read()
    assert src.count(PROBE_MAIN_GUARD) == 1, "test_probing.py main guard not found verbatim"
    src = src.replace(PROBE_MAIN_GUARD, "train_and_predict_with_probe = __erp_fast_wrap(train_and_predict_with_probe)\n\n" + PROBE_MAIN_GUARD)
    LOG("fast-probe shim: stacked per-layer probe training (fp32)")
    code = compile(src, os.path.abspath(script), "exec")
    exec(code, {"__name__": "__main__", "__file__": os.path.abspath(script), "__builtins__": __builtins__,
                "__erp_fast_wrap": fast_probe.wrap})


TRUTH_BUG = (
    "                labels = [self._label_truthfulness(x, l) for x, l in zip(items, labels)]\n"
    "                raise NotImplementedError(f\"Labeling not implemented for {self.template_type}\")\n"
)


ROC_ANCHOR = "        if 'ROCStories' in self.dataset_name:\n"
ROC_INSERT = (
    "            # erp_compat: ROCStories classes = this run's TinyStories top-4 classes, same indices\n"
    "            _tiny = pd.read_pickle(f'data/labeled_responses/TinyStories/augmented_balanced_story_continuation_{self.model_name}_labeled_responses.pkl')\n"
    "            _m = _tiny.groupby('info')['label'].agg(lambda s: sorted(set(int(v) for v in s)))\n"
    "            assert len(_m) == 4 and all(len(v) == 1 for v in _m), _m\n"
    "            # insertion order 0..3 matters: upstream re-indexes by enumerating this dict\n"
    "            label_mappings[self.model_name] = {str(v[0]): a for a, v in sorted(_m.items(), key=lambda kv: kv[1][0])}\n"
    "            assert list(label_mappings[self.model_name]) == ['0', '1', '2', '3'], label_mappings[self.model_name]\n"
    "            print('erp_compat ROCStories mapping from TinyStories run:', label_mappings[self.model_name])\n"
)


CSQA_ANCHOR = "        top_labels = label_counts.nlargest(num_options).index.tolist()[:3]\n"
CSQA_INSERT = (
    "        if 'commonsense' in self.dataset_name:  # erp_compat: classes A-C, aligned with SocialIQA\n"
    "            top_labels = sorted(int(l) for l in label_counts.index.tolist() if int(l) < 3)\n"
    "            assert top_labels == [0, 1, 2], top_labels\n"
    "            print('erp_compat CommonsenseQA classes fixed to A-C')\n")


def _run_add_labels_fixed(script: str) -> None:
    """Upstream bug fixes in add_labels.py, applied by exact-text patch at run time:
    (a) the 'truthfulness' branch computes the labels and then unconditionally raises
        NotImplementedError (a stray line, evidently meant as an else-branch; _label_truthfulness
        and _augment_truthfulness are fully implemented).  Drop only that raise.
    (b) ROCStories (cross-dataset test for character choice) keeps only 4 animals using a mapping
        hard-coded per model name -- the authors' own TinyStories top-4 (models not listed crash
        with UnboundLocalError).  The probe is trained on *this run's* TinyStories classes, whose
        top-4/order can differ (Llama-3-8B-Instruct: raccoon,rabbit,squirrel,owl here vs
        rabbit,squirrel,cat,owl hard-coded), so the mapping is rebuilt from this run's TinyStories
        labeled file for every model, keeping class indices aligned with the trained probes.
    (c) CommonsenseQA classes fixed to A-C (docstring item 12)."""
    src = open(script).read()
    assert src.count(TRUTH_BUG) == 1, "add_labels.py truthfulness block not found verbatim"
    src = src.replace(TRUTH_BUG, TRUTH_BUG.split("\n")[0] + "\n")
    assert src.count(ROC_ANCHOR) == 1, "add_labels.py ROCStories block not found verbatim"
    src = src.replace(ROC_ANCHOR, ROC_ANCHOR + ROC_INSERT)
    assert src.count(CSQA_ANCHOR) == 1, "add_labels.py multiple-choice top-3 line not found verbatim"
    src = src.replace(CSQA_ANCHOR, CSQA_ANCHOR + CSQA_INSERT)
    LOG("add_labels shim: removed stray NotImplementedError after truthfulness labeling; "
        "ROCStories classes taken from this run's TinyStories mapping; CommonsenseQA classes A-C")
    code = compile(src, os.path.abspath(script), "exec")
    exec(code, {"__name__": "__main__", "__file__": os.path.abspath(script), "__builtins__": __builtins__})


if __name__ == "__main__":
    main()
