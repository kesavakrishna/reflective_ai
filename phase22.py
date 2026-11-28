"""Phase 22: Gemma 3 12B, locally in 4-bit, as the fit checker (phase 19's prediction 1). See RESULTS.md ("Phase 22 design").

The same Yes/No margin as the 4B self-check (fit_check.self_margin): logit("Yes") - logit("No") at the first
reply token, with phase 11's SELF_PROMPT and phase 15's STEP_PROMPT. Gemma 3 4B still answers every question.
NF4 decoder layers on the GPU; embeddings, the tied LM head and the vision tower on the CPU (bf16).

  python phase22.py pilot      # load, 10 items, timing and memory
  python phase22.py score      # every fired item of the phase 11 / dev / phase 13 / phase 21 / phase 25 sets -> margins_{self,step}.csv
  python phase22.py analyze    # phase 19's tables with the g12 arms -> runs/gemma3-4b-phase22/analysis.md
"""

import os
import shutil
import sys
import time

import numpy as np
import pandas as pd

OUT = os.path.join("runs", "gemma3-4b-phase22")
G12 = "google/gemma-3-12b-it"


def load():
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig
    from transformers import AutoConfig
    # bitsandbytes can't offload a 4-bit layer to the CPU (its quant state is lost on the meta device), so every
    # decoder layer stays on the GPU in NF4, and only the unquantized embeddings / tied LM head (1 B parameters,
    # bf16) and the unused vision tower live on the CPU.
    n = AutoConfig.from_pretrained(G12).text_config.num_hidden_layers
    dmap = {"model.vision_tower": "cpu", "model.multi_modal_projector": "cpu", "model.language_model.embed_tokens": "cpu",
            "lm_head": "cpu", "model.language_model.norm": 0, "model.language_model.rotary_emb": 0,
            "model.language_model.rotary_emb_local": 0, **{f"model.language_model.layers.{i}": 0 for i in range(n)}}
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                           llm_int8_enable_fp32_cpu_offload=True,
                           llm_int8_skip_modules=["vision_tower", "multi_modal_projector", "lm_head", "embed_tokens"])
    model = AutoModelForImageTextToText.from_pretrained(G12, quantization_config=q, device_map=dmap, dtype=torch.bfloat16)
    model.eval()
    # The CPU-mapped modules come back on the meta device (no weights) under a 4-bit load. Only the embedding
    # matrix is needed (the vision tower is never called, and the LM head is tied to it), so load it from the
    # checkpoint onto the CPU; margin() embeds on the CPU, runs the decoder on the GPU, and projects on the CPU.
    import glob
    import json
    from safetensors import safe_open
    snap = glob.glob(os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub",
                                  "models--google--gemma-3-12b-it", "snapshots", "*"))[0]
    key = "language_model.model.embed_tokens.weight"
    shard = json.load(open(os.path.join(snap, "model.safetensors.index.json")))["weight_map"][key]
    with safe_open(os.path.join(snap, shard), framework="pt") as f:
        W = f.get_tensor(key).to(torch.bfloat16)
    emb = model.model.language_model.embed_tokens
    model._p22 = {"W": W, "scale": float(emb.scalar_embed_scale), "dev": torch.device("cuda:0")}
    import gc
    gc.collect()  # the checkpoint's bf16 shards are read on the CPU during the 4-bit load; free them before scoring
    import psutil
    print(f"loaded; process private memory {psutil.Process().memory_info().private / 2**30:.1f} GiB", flush=True)
    return model, AutoTokenizer.from_pretrained(G12)


def margin(model, tok, prompt):
    import torch
    yes, no = (tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "No"))
    enc = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True)
    P = model._p22
    with torch.no_grad():
        x = (P["W"][enc["input_ids"][0]] * torch.tensor(P["scale"], dtype=torch.bfloat16))[None].to(P["dev"])
        h = model.model.language_model(inputs_embeds=x, attention_mask=enc["attention_mask"].to(P["dev"])).last_hidden_state
        logits = (h[0, -1].to("cpu", torch.bfloat16) @ P["W"].T).float()  # tied LM head; Gemma 3 has no final softcap
    return float(logits[yes] - logits[no]), tok.decode([int(logits.argmax())])


def items():
    import phase14 as P14
    import phase21 as P21
    import phase25 as P25
    rows = {}
    for t, (scores, *_r) in {**P14.sets(), **P21.sets(), **P25.sets()}.items():
        if os.path.exists(scores):
            s = pd.read_csv(scores)
            for r in s[s["fired"]].itertuples():
                rows[(r.top1_question, r.top1_answer, r.question)] = t
    return rows


def pilot():
    import torch
    from fit_check import SELF_PROMPT
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    model, tok = load()
    print(f"loaded in {time.time() - t0:.0f}s; GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB; "
          f"devices {sorted(set(str(v) for v in model.hf_device_map.values()))}", flush=True)
    s = pd.read_csv(os.path.join("runs", "gemma3-4b-fitgate", "scores_twohop.csv")).query("fired").head(5)
    n = pd.read_csv(os.path.join("runs", "gemma3-4b-fitgate", "scores_neardup.csv")).query("fired & own").head(5)
    for r in pd.concat([s, n]).itertuples():
        t = time.time()
        m, first = margin(model, tok, SELF_PROMPT.format(stored_q=r.top1_question, stored_a=r.top1_answer, q=r.question))
        print(f"{time.time() - t:5.1f}s  g12 {m:+6.2f} {first!r:8}  4b {r.self_margin:+6.2f}  {r.question[:60]}", flush=True)


def score():
    from fit_check import SELF_PROMPT, STEP_PROMPT
    os.makedirs(OUT, exist_ok=True)
    todo_all = items()
    model, tok = None, None
    for pn, pr in (("self", SELF_PROMPT), ("step", STEP_PROMPT)):
        path = os.path.join(OUT, f"margins_{pn}.csv")
        done = pd.read_csv(path, keep_default_na=False) if os.path.exists(path) else pd.DataFrame(
            columns=["stored_question", "stored_answer", "question", "margin", "first", "reply", "sec"])
        have = set(zip(done["stored_question"], done["question"]))
        todo = [k for k in todo_all if (k[0], k[2]) not in have]
        print(f"g12 {pn}: {len(todo)} to score ({len(have)} done)", flush=True)
        rows = done.to_dict("records")
        if todo and model is None:
            model, tok = load()
        t0 = time.time()
        for i, (sq, sa, q) in enumerate(todo):
            t = time.time()
            m, first = margin(model, tok, pr.format(stored_q=sq, stored_a=sa, q=q))
            rows.append({"stored_question": sq, "stored_answer": sa, "question": q, "margin": m, "first": first,
                         "reply": "Yes" if m > 0 else "No", "sec": time.time() - t})
            if (i + 1) % 50 == 0:
                pd.DataFrame(rows).to_csv(path, index=False)
                print(f"  {pn}: {i + 1} / {len(todo)}  {time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"g12 {pn}: done, {len(rows)} in file -> {path}", flush=True)


def analyze():
    """Phase 19's analysis, run on a directory that holds both checkers' replies."""
    import phase19 as P19
    d = os.path.join(OUT, "with_kimi")
    os.makedirs(d, exist_ok=True)
    for pn in P19.PROMPTS:
        shutil.copy(os.path.join(P19.OUT, f"replies_kimi_{pn}.csv"), d)
        m = pd.read_csv(os.path.join(OUT, f"margins_{pn}.csv"), keep_default_na=False)
        m[["stored_question", "stored_answer", "question", "reply", "sec"]].to_csv(os.path.join(d, f"replies_g12_{pn}.csv"), index=False)
    shutil.copy(os.path.join(P19.OUT, "frontier.txt"), d)
    open(os.path.join(d, "models.txt"), "w").write(G12 + "\n" + P19.frontier() + "\n")
    P19.OUT = d
    P19.analyze()
    shutil.copy(os.path.join(d, "analysis.md"), os.path.join(OUT, "analysis.md"))


if __name__ == "__main__":
    {"pilot": pilot, "score": score, "analyze": analyze}[sys.argv[1]]()
