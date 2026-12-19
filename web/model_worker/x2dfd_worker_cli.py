#!/usr/bin/env python3

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import traceback

from pathlib import Path


DEFAULT_X2ROOT = "/home/aiotlab/hoangan/projects/X2DFD"


# ---------------------------------------------------------------------------
# Train/inference parity (audit 2026-10-30, AUDIT.md P4-P6).
#
# The LoRA router4_x2dfd_FINAL_CLEAN was trained by LLaVA train.py with
#   --version v1                         -> conversation template conv_templates["v1"]
#   human turn "\nIs this image real or fake? And the {alias} score is {s:.3f}."
#                                        -> no "<image>" token in any of the 24,000 SFT
#                                           samples, so LLaVA dropped the image features
#                                           (llava_arch: image_features[0:0]).
# X2DFD's single_image_infer_with_scores() instead picks conv "llava_v0" (adapter dir
# name has no "v1") and prepends "<im_start><image><im_end>\n" plus image features, a
# token sequence the LoRA never saw. Here the prompt is tokenized exactly as in training;
# model loading and the real/fake logit read-out are X2DFD's.
# ---------------------------------------------------------------------------

TRAIN_CONV_TEMPLATE = "v1"


def _x2root():

    x2root = Path(
        os.environ.get(
            "X2DFD_PROJECT_ROOT",
            DEFAULT_X2ROOT,
        )
    ).resolve()

    if not x2root.exists():
        raise RuntimeError(
            f"X2DFD root missing: {x2root}"
        )

    if str(x2root) not in sys.path:
        sys.path.insert(0, str(x2root))

    return x2root


def build_train_prompt(question):
    """Full LLaVA prompt string, identical to the prompt part LoRA training tokenized."""

    _x2root()

    from llava.conversation import conv_templates

    if question.count("<image>") > 1 or ("<image>" in question and not question.startswith("<image>\n")):
        # LLaVA preprocess_multimodal moves the single <image> to the front as "<image>\n".
        raise ValueError("Training prompts carry at most one leading '<image>\\n'")

    conv = conv_templates[TRAIN_CONV_TEMPLATE].copy()
    conv.append_message(conv.roles[0], question)
    conv.append_message(conv.roles[1], None)

    return conv.get_prompt()


# Every SFT answer (router4_x2dfd_FINAL_CLEAN 24,000/24,000, V3 30,000/30,000) starts with this prefix and puts
# the label right after it ("This image is real." / "This image is fake.").
ANSWER_PREFIX = "This image is"


def _prepare(question, model_path, model_base, image_path=None):
    """Model, tokenizer, training-template input_ids and (only if the prompt has <image>) image kwargs."""

    _x2root()

    from llava.constants import IMAGE_TOKEN_INDEX
    from llava.mm_utils import tokenizer_image_token
    from utils.lora_inference import _get_or_load_model

    tokenizer, model, image_processor, _ = _get_or_load_model(
        model_path,
        model_base,
    )

    # Image features only when the prompt has the token, exactly as LLaVA training
    # (LazySupervisedDataset: expand2square pad with processor mean, CLIP preprocess).
    image_kwargs = {}
    if "<image>" in question:
        from PIL import Image
        from llava.mm_utils import process_images

        if image_path is None:
            raise ValueError("Prompt has <image> but no image was given")
        img = Image.open(image_path).convert("RGB")
        dtype = next(model.parameters()).dtype
        image_kwargs = dict(
            images=process_images([img], image_processor, model.config).to(model.device, dtype=dtype),
            image_sizes=[img.size],
        )

    input_ids = tokenizer_image_token(
        build_train_prompt(question),
        tokenizer,
        IMAGE_TOKEN_INDEX,
        return_tensors="pt",
    ).unsqueeze(0).to(model.device)

    return tokenizer, model, input_ids, image_kwargs


def _generate(question, model_path, model_base, max_new_tokens, with_scores, image_path=None, streamer=None):

    import torch

    tokenizer, model, input_ids, image_kwargs = _prepare(question, model_path, model_base, image_path)
    if streamer is not None:
        streamer.tokenizer = tokenizer
        image_kwargs = dict(image_kwargs, streamer=streamer)

    with torch.inference_mode():
        out = model.generate(
            input_ids,
            attention_mask=torch.ones_like(input_ids),
            do_sample=False,
            num_beams=1,
            max_new_tokens=max(int(max_new_tokens), 1),
            use_cache=True,
            return_dict_in_generate=True,
            output_scores=with_scores,
            **image_kwargs,
        )

    return tokenizer, out


def label_ids(tokenizer):
    real_id = tokenizer.encode("real", add_special_tokens=False)
    fake_id = tokenizer.encode("fake", add_special_tokens=False)
    if len(real_id) != 1 or len(fake_id) != 1:
        raise RuntimeError(f"real/fake are not single tokens: {real_id} {fake_id}")
    return real_id[0], fake_id[0]


def forced_readout(prefix_ids, prefix_argmax, label_argmax, real_logit, fake_logit, real_id, fake_id):
    """Pairwise REAL/FAKE softmax at the position after the forced answer prefix.

    on_template: greedy decoding would itself have produced the prefix and then a real/fake token, i.e. the
    score equals X2DFD's "first generated real/fake token" read-out (X2DFD_CONTINUOUS_SCORE_V3). When it is
    False the score is still defined (the label slot of the trained answer format); it is flagged, never raised.
    """
    import math

    d = float(fake_logit) - float(real_logit)
    fake = 1.0 / (1.0 + math.exp(-d)) if d >= 0 else math.exp(d) / (1.0 + math.exp(d))
    on_template = list(prefix_argmax) == list(prefix_ids) and label_argmax in (real_id, fake_id)
    return {
        "real_score": round(1.0 - fake, 8),
        "fake_score": round(fake, 8),
        "on_template": bool(on_template),
    }


def score_with_train_prompt(question, *, model_path, model_base, max_new_tokens=4, image_path=None):
    """Teacher-forced score: one forward pass over the training prompt + ANSWER_PREFIX, REAL/FAKE pairwise
    softmax of the logits at the next position (the label slot of every SFT answer). Equal to the generate-based
    read-out whenever greedy decoding follows the template (verified: R6 300 frames, score table); unlike it,
    never fails when the LoRA drifts off-template (e.g. first token "ant", R6 31/10). max_new_tokens is unused
    (kept for the worker protocol)."""

    import torch

    tokenizer, model, input_ids, image_kwargs = _prepare(question, model_path, model_base, image_path)
    real_id, fake_id = label_ids(tokenizer)
    prefix_ids = tokenizer(ANSWER_PREFIX, add_special_tokens=False).input_ids
    m = len(prefix_ids)
    ids = torch.cat([input_ids, torch.tensor([prefix_ids], device=input_ids.device)], dim=1)

    with torch.inference_mode():
        logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False,
                       **image_kwargs).logits[0, -m - 1:].float()

    r = forced_readout(
        prefix_ids,
        [int(x) for x in logits[:m].argmax(-1)],
        int(logits[m].argmax()),
        logits[m, real_id],
        logits[m, fake_id],
        real_id,
        fake_id,
    )
    label = "fake" if r["fake_score"] >= 0.5 else "real"
    return {
        "answer": f"{ANSWER_PREFIX} {label}",
        "label_step": m,
        **r,
    }


def explain_with_train_prompt(question, *, model_path, model_base, max_new_tokens=512, image_path=None):

    tokenizer, out = _generate(
        question,
        model_path,
        model_base,
        max_new_tokens,
        False,
        image_path,
    )

    return tokenizer.batch_decode(
        out.sequences,
        skip_special_tokens=True,
    )[0].strip()


class GenerationCancelled(Exception):
    """V7 speed: a verdict request is waiting for the GPU; stop this explanation (it is regenerated later, greedy,
    so the final text is unchanged)."""


class PartialTextStreamer:
    """V6 streaming: HF generate() calls put() with the prompt ids first, then each new token (greedy, batch 1).
    Every `every` new tokens, `emit(text_so_far)` is called with the decode of the new tokens so far.
    Display only: the final answer is still decoded from generate()'s output sequences (explain_with_train_prompt),
    so streaming cannot change the explanation text."""

    def __init__(self, emit, every=4, cancel_file=None):
        self.emit, self.every, self.tokenizer = emit, max(int(every), 1), None
        self.ids, self._first, self._last = [], True, ""
        self.cancel_file = cancel_file

    def put(self, value):
        if self.cancel_file and os.path.exists(self.cancel_file):
            raise GenerationCancelled(self.cancel_file)
        if self._first:  # prompt ids (or the empty ids LLaVA passes with inputs_embeds)
            self._first = False
            return
        self.ids.extend(int(v) for v in value.reshape(-1).tolist())
        if len(self.ids) % self.every == 0:
            self._flush()

    def end(self):
        self._flush()

    def _flush(self):
        text = self.tokenizer.decode(self.ids, skip_special_tokens=True).strip()
        if text and text != self._last:
            self._last = text
            self.emit(text)


def explain_stream_with_train_prompt(question, *, model_path, model_base, max_new_tokens=512, image_path=None,
                                     emit=None, every=4, cancel_file=None):
    """Same generate() call as explain_with_train_prompt + a display-only streamer; same final decode."""

    tokenizer, out = _generate(
        question,
        model_path,
        model_base,
        max_new_tokens,
        False,
        image_path,
        streamer=PartialTextStreamer(emit or (lambda t: None), every, cancel_file),
    )

    return tokenizer.batch_decode(
        out.sequences,
        skip_special_tokens=True,
    )[0].strip()


def _load_infer_function():

    return (
        score_with_train_prompt,
        explain_with_train_prompt,
    )


def _run_one(
    score_fn,
    explain_fn,
    *,
    mode,
    image,
    prompt,
    lora_dir,
    base_model,
    max_new_tokens,
    emit=None,
    stream_every=4,
    cancel_file=None,
):

    image_path = (
        Path(image)
        .expanduser()
        .resolve(strict=True)
    )

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Input image missing: {image_path}"
        )

    # stdout stays JSON-only.
    with contextlib.redirect_stdout(
        sys.stderr
    ):

        if mode == "score":

            # The image is only tokenized when the prompt has "<image>" (LoRA trained
            # with image tokens); FINAL_CLEAN prompts have none (see build_train_prompt).
            result = score_fn(
                prompt,
                model_path=lora_dir,
                model_base=base_model,
                max_new_tokens=max_new_tokens,
                image_path=str(image_path),
            )

            return {
                "ok": True,
                "mode": "score",
                "answer": result.get("answer"),
                "label_step": result.get("label_step"),
                "real_score":
                    result.get("real_score"),
                "fake_score":
                    result.get("fake_score"),
                "on_template":
                    result.get("on_template"),
            }

        if mode == "explain":

            # Greedy continuation of the same training prompt, returned unmodified.
            answer = explain_fn(
                prompt,
                model_path=lora_dir,
                model_base=base_model,
                max_new_tokens=max_new_tokens,
                image_path=str(image_path),
            )

            return {
                "ok": True,
                "mode": "explain",
                "answer": answer,
            }

        if mode == "explain_stream":

            # V6: partial lines {"partial": ...} are written by `emit` while generating; this final line is the
            # same text explain mode returns (same generate call and decode).
            try:
                answer = explain_stream_with_train_prompt(
                    prompt,
                    model_path=lora_dir,
                    model_base=base_model,
                    max_new_tokens=max_new_tokens,
                    image_path=str(image_path),
                    emit=emit,
                    every=stream_every,
                    cancel_file=cancel_file,
                )
            except GenerationCancelled:
                return {"ok": True, "mode": "explain_stream", "cancelled": True, "done": True}

            return {
                "ok": True,
                "mode": "explain_stream",
                "answer": answer,
                "done": True,
            }

        raise ValueError(
            f"Unknown X2DFD mode: {mode}"
        )


def server_mode(args):

    score_fn, explain_fn = _load_infer_function()

    protocol_out = sys.stdout

    print(
        "[X2DFD_SERVER] READY",
        file=sys.stderr,
        flush=True,
    )

    for raw in sys.stdin:

        raw = raw.strip()

        if not raw:
            continue

        try:
            req = json.loads(raw)

            def emit(text):
                protocol_out.write(json.dumps({"ok": True, "partial": text}, ensure_ascii=False) + "\n")
                protocol_out.flush()

            response = _run_one(
                score_fn,
                explain_fn,

                mode=req.get(
                    "mode",
                    "score",
                ),

                image=req["image"],
                prompt=req["prompt"],

                lora_dir=(
                    req.get("lora_dir")
                    or args.lora_dir
                ),

                base_model=(
                    req.get("base_model")
                    or args.base_model
                ),

                max_new_tokens=int(
                    req.get(
                        "max_new_tokens",
                        args.max_new_tokens,
                    )
                ),
                emit=emit,
                stream_every=int(req.get("stream_every", 4)),
                cancel_file=req.get("cancel_file"),
            )

        except Exception as e:

            traceback.print_exc(
                file=sys.stderr
            )

            response = {
                "ok": False,
                "error_type": type(e).__name__,
                "error": str(e),
            }

        protocol_out.write(
            json.dumps(
                response,
                ensure_ascii=False,
            ) + "\n"
        )

        protocol_out.flush()


def oneshot_mode(args):

    score_fn, explain_fn = _load_infer_function()

    try:
        result = _run_one(
            score_fn,
            explain_fn,
            mode=args.mode,
            image=args.image,
            prompt=args.prompt,
            lora_dir=args.lora_dir,
            base_model=args.base_model,
            max_new_tokens=args.max_new_tokens,
        )

        print(
            json.dumps(
                result,
                ensure_ascii=False,
            )
        )

    except Exception as e:

        print(
            f"X2DFD inference failed: "
            f"{type(e).__name__}: {e}",
            file=sys.stderr,
        )

        raise SystemExit(1)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--server",
        action="store_true",
    )

    parser.add_argument(
        "--mode",
        choices=[
            "score",
            "explain",
        ],
        default="score",
    )

    parser.add_argument("--image")
    parser.add_argument("--prompt")

    parser.add_argument(
        "--lora-dir",
        required=True,
    )

    parser.add_argument(
        "--base-model",
        required=True,
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=4,
    )

    args = parser.parse_args()

    if args.server:
        server_mode(args)
        return

    if not args.image or not args.prompt:
        parser.error(
            "--image and --prompt required "
            "outside --server mode"
        )

    oneshot_mode(args)


if __name__ == "__main__":
    main()
