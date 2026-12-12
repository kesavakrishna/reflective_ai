"""LLM client. Generation via OpenAI-compatible endpoint (NVIDIA NIM default, Ollama-swappable)
or a local Hugging Face model (LLM_BACKEND=local) whose activations we can inspect;
embeddings via a local sentence-transformers model — no API, no rate limits, never deprecated.
See NOTES.md for the provider rationale."""

import hashlib
import json
import os
import time

from openai import (
    OpenAI,
    RateLimitError,
    InternalServerError,
    APITimeoutError,
    APIConnectionError,
)
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

# Generation: any OpenAI-compatible endpoint. NVIDIA by default; for Ollama set
# LLM_BASE_URL=http://localhost:11434/v1 and LLM_MODEL=<local model>, key is ignored.
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "meta/llama-3.3-70b-instruct")
LLM_API_KEY = os.getenv("LLM_API_KEY") or os.getenv("NVIDIA_API_KEY") or "ollama"

# Local backend: runs the model in-process so interpretability code can reach its activations.
# 8-bit because Gemma 3 4B in bf16 (~8.6GB) doesn't fit the 8GB RTX 4060.
LLM_BACKEND = os.getenv("LLM_BACKEND", "api")  # "api" or "local"
LOCAL_MODEL = os.getenv("LOCAL_MODEL", "google/gemma-3-4b-it")
LOCAL_8BIT = os.getenv("LOCAL_8BIT", "1") == "1"
LOCAL_MAX_NEW_TOKENS = int(os.getenv("LOCAL_MAX_NEW_TOKENS", "256"))  # reflect.py lessons need room

# Embeddings: local, CPU-friendly. all-MiniLM-L6-v2 is 384-dim (must match EMBED_DIM in memory.py).
EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")

# LLM_TIMEOUT (s): a hung request otherwise waits 600 s x 3 inside the client (phase 10 build stalled 30 min)
# LLM_MAX_RETRIES: the client's own retries, on top of _with_retry's (default 2, the client default)
_client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY, timeout=float(os.getenv("LLM_TIMEOUT", "600")),
                 max_retries=int(os.getenv("LLM_MAX_RETRIES", "2")))
LLM_LOG_CALLS = os.getenv("LLM_LOG_CALLS") == "1"  # print each API call's model and duration
_embed_model = SentenceTransformer(EMBED_MODEL)
RETRY_DELAYS = [15, 30, 60]


# LLM_HANG_AFTER (s, opt-in): a connection the server drops after this long is treated as a timeout. Nemotron
# reasons for minutes on some prompts and the gateway cuts the request (seen at 340-520 s; the slowest call that
# succeeded took 276 s); at temperature 0 a retry runs just as long.
LLM_HANG_AFTER = float(os.getenv("LLM_HANG_AFTER", "0"))


# A failure that took longer than all the client's own tries allow means the process was suspended (the laptop slept,
# phase 10: drops "after" 946-2346 s). That says nothing about the prompt, so it's retried without using up a retry,
# but only MAX_SUSPENDED times: phase 62 retried a hanging endpoint for 17 h.
SUSPENDED_AFTER = _client.timeout * (_client.max_retries + 1) + 60
MAX_SUSPENDED = 3


def _with_retry(fn, label, exc, no_retry=()):
    delays = list(RETRY_DELAYS)
    suspended = 0
    while True:
        t0 = time.time()
        try:
            return fn()
        except exc as e:
            elapsed = time.time() - t0
            if elapsed > SUSPENDED_AFTER and suspended < MAX_SUSPENDED:
                suspended += 1
                print(f"  [{type(e).__name__} on {label} after {elapsed:.0f}s, longer than its tries allow: "
                      f"the process was suspended or the endpoint hangs; retrying]", flush=True)
                time.sleep(15)
                continue
            if (LLM_HANG_AFTER and isinstance(e, APIConnectionError) and not isinstance(e, APITimeoutError)
                    and elapsed > LLM_HANG_AFTER):
                print(f"  [{type(e).__name__} on {label} after {elapsed:.0f}s: treated as a timeout]", flush=True)
                raise APITimeoutError(request=e.request) from e
            if not delays or isinstance(e, no_retry):
                if isinstance(e, APITimeoutError):
                    print(f"  [{type(e).__name__} on {label} after {elapsed:.0f}s]", flush=True)
                raise
            delay = delays.pop(0)
            print(f"  [{type(e).__name__} on {label} after {elapsed:.0f}s, sleeping {delay}s]", flush=True)
            time.sleep(delay)


# LLM_CACHE (opt-in): a JSONL file of finished API replies, keyed by model + prompt. A builder that was stopped
# (Claude Code's memory reaper, phase 10-11) reruns from the start and gets its finished calls back instantly.
# Temperature is 0, so a cached reply stands for the one a rerun would ask for. Only successful calls are stored.
LLM_CACHE = os.getenv("LLM_CACHE")
_cache = {}
if LLM_CACHE and os.path.exists(LLM_CACHE):
    with open(LLM_CACHE, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                _cache[d["key"]] = d["reply"]


def _cache_key(model, prompt):
    return hashlib.sha256(f"{model}\n{prompt}".encode("utf-8")).hexdigest()


_local = None  # (model, tokenizer), loaded on first use so the API path never imports CUDA stuff


def load_local():
    """Load the local model once. Public so interpretability code can share the same instance."""
    global _local
    if _local is None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig
        from transformers.utils import logging as hf_logging

        hf_logging.disable_progress_bar()  # per-tensor loading bar floods eval logs
        quant = BitsAndBytesConfig(load_in_8bit=True) if LOCAL_8BIT else None
        model = AutoModelForImageTextToText.from_pretrained(
            LOCAL_MODEL,
            quantization_config=quant,
            dtype=torch.bfloat16,
            device_map="cuda",
        )
        model.eval()
        _local = (model, AutoTokenizer.from_pretrained(LOCAL_MODEL))
    return _local


def _generate_local(prompt):
    import torch

    model, tok = load_local()
    inputs = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    ).to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=LOCAL_MAX_NEW_TOKENS, do_sample=False)  # greedy = temp 0
    return tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def generate(prompt, model=None):
    if LLM_BACKEND == "local":
        return _generate_local(prompt)

    key = _cache_key(model or LLM_MODEL, prompt) if LLM_CACHE else None
    if key in _cache:
        return _cache[key]

    def _call():
        t0 = time.time()
        resp = _client.chat.completions.create(
            model=model or LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,  # deterministic — the experiment needs reproducible answers
        )
        if LLM_LOG_CALLS:
            print(f"  [api {model or LLM_MODEL}: {time.time() - t0:.0f}s]", flush=True)
        return resp.choices[0].message.content or ""
    # 429s plus transient 5xx / network blips (NVIDIA threw a 504 mid-run) are all retryable.
    retryable = (RateLimitError, InternalServerError, APITimeoutError, APIConnectionError)
    # temperature 0: a prompt that timed out times out again. APITimeoutError subclasses APIConnectionError,
    # so it must be excluded by type (leaving it out of `retryable` alone didn't stop the retries).
    no_retry = (APITimeoutError,) if os.getenv("LLM_NO_TIMEOUT_RETRY") == "1" else ()
    reply = _with_retry(_call, label="generate", exc=retryable, no_retry=no_retry)
    if LLM_CACHE:
        _cache[key] = reply
        with open(LLM_CACHE, "a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "reply": reply}) + "\n")
    return reply


def embed(text):
    return _embed_model.encode(text).tolist()
