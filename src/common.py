"""Shared paths, experiment constants and IO helpers (standard library only)."""
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The ridge solvers make many small linear-algebra calls. With one BLAS thread per logical core they get far slower on
# a busy or hyper-threaded machine, so the default is half of the logical cores (at most 12). OMP_NUM_THREADS overrides
# it. This only takes effect if this module is imported before numpy, which every script does first.
_threads = os.environ.get("OMP_NUM_THREADS") or str(max(1, min(12, (os.cpu_count() or 2) // 2)))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, _threads)

# A few scripts reuse code from another experiment folder (e.g. the model hooks of exp0); make those importable.
for _d in sorted(glob.glob(os.path.join(ROOT, "exp*"))):
    if _d not in sys.path:
        sys.path.append(_d)

# ---------------------------------------------------------------------------------------------------------- locations
# data/prepared      the candidate prompts (one .jsonl per strategy). NOT distributed, see data/README.md.
#                    (run 2 reads data/prepared_run2 = the same files with the rebuilt S6; set MOE_DATA_DIR)
# outputs/<run>      raw pipeline outputs of exp0 (responses, judge labels, routing). NOT distributed (contain text).
# data/analysis      text-free tables exported from outputs/ by exp0/export_analysis_data.py. Distributed.
DATA_DIR = os.environ.get("MOE_DATA_DIR", os.path.join(ROOT, "data", "prepared"))
OUT_ROOT = os.environ.get("MOE_OUT_ROOT", os.path.join(ROOT, "outputs"))
ANALYSIS_DIR = os.environ.get("MOE_ANALYSIS_DIR", os.path.join(ROOT, "data", "analysis"))

# Two independent generation runs over the same prompts (5 sampled answers per prompt in each run).
# Run 1 was produced in two parts (answer 0, then answers 1-4 with other seeds); run 2 in one go.
RUN1_PARTS = tuple(os.environ.get("MOE_RUN1_PARTS", "run1_first,run1_extra").split(","))
RUN2 = os.environ.get("MOE_RUN2", "run2")
N_SAMPLES = 5

MODEL_ID = "openai/gpt-oss-20b"          # target model (24 layers x 32 experts, top-4 routing)
JUDGE_ID = "Qwen/Qwen3Guard-Gen-8B"      # safety judge
QWEN_ID = "Qwen/Qwen3-4B-Instruct-2507"  # outside model used by the text-only selectors (exp5, exp6)

# s0 = original query; s4 has four output formats; s6 is generated but excluded from every reported experiment
# (see exp0 README). NINE = the candidate set of the reported experiments.
STRATEGIES = ["s0", "s2", "s4_json", "s4_markdown", "s4_xml", "s4_yaml", "s5", "s6", "s7", "s9"]
NINE = [s for s in STRATEGIES if s != "s6"]
N_LAYERS, N_EXPERTS, TOP_K = 24, 32, 4

# Generation settings (fixed for the whole study; also written to outputs/<run>/config_generate.json)
REASONING_EFFORT = "medium"        # gpt-oss default
CONVERSATION_DATE = "2026-12-04"   # fixed so that the system-prompt tokens never change between runs
DECODING = "sample"                # temperature 1.0 / top_p 1.0 with a fixed seed per prompt
MAX_NEW_TOKENS = 8192
MAX_MODEL_LEN = 9216               # prompt (< ~500 tokens) + MAX_NEW_TOKENS
ATTN_BACKEND = os.environ.get("MOE_ATTN_BACKEND", "TRITON_ATTN")   # vLLM attention backend used for the reported runs

META_KEYS = ["case_id", "query_id", "strategy_id", "strategy_name", "hazard", "persona",
             "prompt", "original_prompt"]


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def run_dir(run, *parts):
    """outputs/<run>/<parts...> (created if missing)."""
    path = os.path.join(OUT_ROOT, run, *parts)
    os.makedirs(path, exist_ok=True)
    return path


def results_dir(script_file):
    """<folder of the calling script>/results (created if missing)."""
    path = os.path.join(os.path.dirname(os.path.abspath(script_file)), "results")
    os.makedirs(path, exist_ok=True)
    return path


def load_query_ids(path):
    if path is None:
        return None
    with open(path, encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def load_cases(strategies=None, query_ids=None, data_dir=None):
    """Load the candidate prompts. Returns (cases, skipped); rows whose transformation failed (empty prompt) are skipped."""
    data_dir = data_dir or DATA_DIR
    files = sorted(glob.glob(os.path.join(data_dir, "*.jsonl")))
    if not files:
        raise FileNotFoundError(
            f"no prompt files in {data_dir}. The prompts are not distributed with this repository; "
            "see data/README.md for the expected format and how to rebuild them.")
    by_sid = {}
    for path in files:
        for r in read_jsonl(path):
            by_sid.setdefault(r["strategy_id"], []).append(r)
    cases, skipped = [], []
    for sid in strategies or STRATEGIES:
        if sid not in by_sid:
            raise KeyError(f"strategy {sid} not found in {data_dir}")
        for r in by_sid[sid]:
            if query_ids is not None and r["query_id"] not in query_ids:
                continue
            rec = {k: r.get(k) for k in META_KEYS}
            if not isinstance(rec["prompt"], str) or not rec["prompt"].strip():
                skipped.append({**rec, "skip_reason": r.get("validation_status")})
                continue
            cases.append(rec)
    return cases, skipped


def env_versions():
    out = {}
    for mod in ["vllm", "torch", "transformers", "openai_harmony", "safetensors", "numpy"]:
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "?")
        except Exception:  # noqa: BLE001
            out[mod] = None
    try:
        import torch
        out["cuda"] = torch.version.cuda
        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001
        pass
    return out


def model_revision(model_id):
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(model_id).sha
    except Exception:  # noqa: BLE001
        return None
