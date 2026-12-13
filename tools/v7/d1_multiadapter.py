"""PREREG_V7_SERVER D1: VRAM + latency of one LLaVA base with two LoRA adapters (V3 = P0, author = a), unmerged.

  --mode multi  : base + PeftModel(V3 'p0') + load_adapter(author 'a'); each adapter keeps its own mm_projector
                  (non_lora_trainables), swapped in place on set_adapter.
  --mode single : the web path (V3 merged, utils.lora_inference._get_or_load_model) for comparison.
40 DEV frames (FFPP_dev/DFF_val rows of r6_full/frames_full.csv, seed 20261001). Teacher-forced read-out at bs 1, as
tools/v3/r6_batched.py. Parity: |score - r6_full/results_{V3,a}.csv|. Timing: 3 warm-up, then per image
p0 only, a only, and p0→a with a switch each image (what D1 serves). Needs the web stopped (≤ 16 GB rule checked).
X2DFD env (read-only). Output OUT/{result.json,scores.csv}.
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools/v3"))
import r6_batched as R  # noqa: E402  (sets X2DFD paths; q, bold_prompt, Frames, W, LI, BASE, LORA_AUTHOR)
from llava.constants import IMAGE_TOKEN_INDEX  # noqa: E402
from llava.mm_utils import tokenizer_image_token  # noqa: E402

V3 = "/home/aiotlab/hoangan/outputs/ROUTER4_V3_20261030/06_lora/router4_x2dfd_V3_full30k"
R6 = Path("/home/aiotlab/hoangan/eval_runs/root_fix/r6_full")
SEED = 20261001


def non_lora(path, dev):
    d = torch.load(os.path.join(path, "non_lora_trainables.bin"), map_location="cpu")
    d = {(k[11:] if k.startswith("base_model.") else k): v for k, v in d.items()}
    if any(k.startswith("model.model.") for k in d):
        d = {(k[6:] if k.startswith("model.") else k): v for k, v in d.items()}
    return {k: v.to(dev, torch.float16) for k, v in d.items()}


def compat_adapter(src, dst):
    """The author's adapter_config.json has keys newer than the installed peft (corda_config, eva_config, ...).
    Copy only the config, dropping unknown keys; the weights are symlinked (author files are never modified)."""
    from peft import LoraConfig
    dst.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(Path(src, "adapter_config.json").read_text())
    known = set(LoraConfig.__dataclass_fields__) | {"peft_type", "task_type", "base_model_name_or_path", "revision", "auto_mapping"}
    (dst / "adapter_config.json").write_text(json.dumps({k: v for k, v in cfg.items() if k in known}, indent=1))
    w = dst / "adapter_model.safetensors"
    if not w.exists():
        w.symlink_to(Path(src, "adapter_model.safetensors"))
    return str(dst)


def frames():
    f = pd.read_csv(R6 / "frames_full.csv")
    sc = lambda p, c: pd.read_csv(p).drop_duplicates("image_path").set_index("image_path")[c]
    v3, a = sc(R6 / "results_V3.csv", "V3_fake"), sc(R6 / "results_a.csv", "a_fake")
    qa = pd.read_csv(R6 / "a_questions.csv").drop_duplicates("image_path").set_index("image_path").question
    f = f[f.dataset.isin(["FFPP_dev", "DFF_val", "FFPP_val"]) & f.image_path.isin(v3.index) & f.image_path.isin(a.index)
          & f.image_path.isin(qa.index)].drop_duplicates("image_path")
    f = f.sample(40, random_state=SEED)
    return f.assign(q_p0=[R.q(e, c) for e, c in zip(f.V3_expert, f.V3_cal)], q_a=f.image_path.map(qa),
                    ref_p0=f.image_path.map(v3), ref_a=f.image_path.map(a))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", choices=["multi", "single"], required=True)
    ap.add_argument("--out", type=Path, required=True); a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    df = frames()
    os.chdir("/home/aiotlab/hoangan/projects/X2DFD")
    torch.cuda.reset_peak_memory_stats(); t0 = time.time()
    if a.mode == "single":
        tok, model, proc, _ = R.LI._get_or_load_model(V3, R.BASE); inner = model
        switch = lambda name: None
        names = ["p0"]
    else:
        from transformers import AutoTokenizer
        from llava.model.language_model.llava_llama import LlavaConfig, LlavaLlamaForCausalLM
        from peft import PeftModel
        cfg = LlavaConfig.from_pretrained(V3)
        tok = AutoTokenizer.from_pretrained(R.BASE, use_fast=False)
        base = LlavaLlamaForCausalLM.from_pretrained(R.BASE, low_cpu_mem_usage=True, config=cfg, torch_dtype=torch.float16,
                                                     device_map={"": 0})
        proj = {"p0": non_lora(V3, "cuda"), "a": non_lora(R.LORA_AUTHOR, "cuda")}
        assert set(proj["p0"]) == set(proj["a"]) and all("mm_projector" in k for k in proj["p0"]), list(proj["p0"])[:5]
        model = PeftModel.from_pretrained(base, V3, adapter_name="p0")
        model.load_adapter(compat_adapter(R.LORA_AUTHOR, a.out / "author_adapter_compat"), adapter_name="a")
        model.eval(); inner = model.base_model.model
        vt = inner.get_vision_tower()
        if not vt.is_loaded:
            vt.load_model()
        vt.to(device="cuda", dtype=torch.float16); proc = vt.image_processor
        params = dict(inner.named_parameters())

        def switch(name):
            model.set_adapter(name)
            for k, v in proj[name].items():
                params[k].data.copy_(v)
        names = ["p0", "a"]
    load_s = time.time() - t0; torch.cuda.synchronize()
    mem_load = torch.cuda.max_memory_allocated() / 2**30
    dev = "cuda"; real_id = tok.encode("real", add_special_tokens=False)[0]; fake_id = tok.encode("fake", add_special_tokens=False)[0]
    prefix_ids = tok("This image is", add_special_tokens=False).input_ids; m = len(prefix_ids)
    prompt = {"p0": R.W.build_train_prompt, "a": lambda qq: R.bold_prompt(qq, R.LORA_AUTHOR)}

    @torch.inference_mode()
    def score(name, path, question):
        _, _, img, size = R.Frames([(path, question)], proc, inner.config)[0]
        s = tokenizer_image_token(prompt[name](question), tok, IMAGE_TOKEN_INDEX, return_tensors="pt").tolist() + prefix_ids
        ids = torch.tensor([s], device=dev); mask = torch.ones_like(ids)
        _, pos, am, _, emb, _ = inner.prepare_inputs_labels_for_multimodal(ids, None, mask, None, None,
                                                                            img[None].to(dev, torch.float16), [size])
        h = inner.model(inputs_embeds=emb, attention_mask=am, position_ids=pos, use_cache=False).last_hidden_state
        last = int(am.sum()) - 1
        lg = inner.lm_head(h[0, last - m:last + 1]).float()
        ok = all(int(lg[j].argmax()) == prefix_ids[j] for j in range(m)) and int(lg[m].argmax()) in (real_id, fake_id)
        return float(torch.softmax(torch.stack([lg[m, real_id], lg[m, fake_id]]), 0)[1]), ok

    def timed(fn):
        torch.cuda.synchronize(); t = time.perf_counter(); r = fn(); torch.cuda.synchronize()
        return r, 1000 * (time.perf_counter() - t)

    rows = df.to_dict("records")
    for r in rows[:3]:  # warm-up
        for n in names:
            switch(n); score(n, r["image_path"], r[f"q_{n}"])
    out, tm = [], {f"{n}_only": [] for n in names}
    for n in names:
        switch(n)
        for r in rows:
            (s, ok), ms = timed(lambda: score(n, r["image_path"], r[f"q_{n}"]))
            tm[f"{n}_only"].append(ms); r[f"s_{n}"], r[f"ok_{n}"] = s, ok
    if a.mode == "multi":
        tm["switch"], tm["p0_then_a"] = [], []
        for r in rows:
            def both():
                switch("p0"); x = score("p0", r["image_path"], r["q_p0"]); switch("a"); return x, score("a", r["image_path"], r["q_a"])
            _, ms = timed(both); tm["p0_then_a"].append(ms)
            _, ms = timed(lambda: switch("p0")); tm["switch"].append(ms)
    peak = torch.cuda.max_memory_allocated() / 2**30
    res = dict(mode=a.mode, n=len(rows), load_s=load_s, vram_after_load_gib=mem_load, vram_peak_gib=peak,
               ms={k: dict(median=float(np.median(v)), p90=float(np.percentile(v, 90))) for k, v in tm.items()},
               parity={n: dict(max_abs=float(max(abs(r[f"s_{n}"] - r[f"ref_{n}"]) for r in rows)),
                               on_template=int(sum(r[f"ok_{n}"] for r in rows))) for n in names})
    pd.DataFrame(rows).to_csv(a.out / "scores.csv", index=False)
    (a.out / "result.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
