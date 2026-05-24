"""RunPod Serverless handler for GOT-OCR-2.0 (StepFun).

GOT-OCR-2.0 is a ~580M-param end-to-end OCR model. Unlike a general VLM
(olmOCR, Qwen2.5-VL) it doesn't take freeform instructions; instead it
exposes a small set of OCR-specific modes via processor flags. That gives
up flexibility but buys ~5-10x faster per-image latency than a 7B VLM.

Modes (event["input"]["mode"]):
    "plain"   - plain-text OCR (default)
    "format"  - markdown / LaTeX-formatted output (tables, equations, formulas)
    "box"     - OCR a specific bounding box (requires "box": [x1,y1,x2,y2])
    "color"   - OCR text inside a colored region (requires "color": "red"|"blue"|"green")
    "crop"    - multi-crop mode for very large pages (optional "max_patches": int)
    "multi"   - multi-page OCR (requires "images": [url|b64, ...])

Input schema (event["input"]):
    image:          str   - HTTPS URL or base64 image (required for all modes except "multi")
    images:         list  - list of URLs/base64 (only for mode="multi")
    mode:           str   - one of the modes above (default "plain")
    box:            list  - [x1, y1, x2, y2] for mode="box"
    color:          str   - "red" | "blue" | "green" for mode="color"
    max_patches:    int   - patch cap for mode="crop" (default 5)
    max_new_tokens: int   - generation cap (default 4096)

Returns:
    { "text": str, "mode": str, "timing": {...} }
"""
import base64
import io
import os
import time
import traceback
from typing import Any

import requests
import runpod
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_NAME = os.environ.get("MODEL_NAME", "stepfun-ai/GOT-OCR-2.0-hf")
HF_CACHE = os.environ.get("HF_HOME", "/opt/hf-cache")
MAX_IMAGE_EDGE = int(os.environ.get("MAX_IMAGE_EDGE", "1536"))

_model = None
_processor = None


def _load_model() -> None:
    global _model, _processor
    if _model is not None:
        return
    print(
        f"[init] torch={torch.__version__} cuda_available={torch.cuda.is_available()} "
        f"device_count={torch.cuda.device_count()} "
        f"device_name={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}",
        flush=True,
    )
    if not torch.cuda.is_available():
        raise RuntimeError(
            "no CUDA device visible — the endpoint is running on a CPU worker. "
            "Set a GPU type on the RunPod endpoint."
        )

    print(f"[init] loading {MODEL_NAME} (cache={HF_CACHE})", flush=True)
    _processor = AutoProcessor.from_pretrained(MODEL_NAME, cache_dir=HF_CACHE)
    _model = AutoModelForImageTextToText.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        cache_dir=HF_CACHE,
    ).eval().cuda()
    print(
        f"[init] model ready — device={next(_model.parameters()).device} "
        f"dtype={next(_model.parameters()).dtype}",
        flush=True,
    )


def _fetch_image(image_input: str) -> Image.Image:
    if image_input.startswith("http://") or image_input.startswith("https://"):
        resp = requests.get(image_input, timeout=30)
        resp.raise_for_status()
        img = Image.open(io.BytesIO(resp.content)).convert("RGB")
    else:
        if image_input.startswith("data:"):
            image_input = image_input.split(",", 1)[1]
        raw = base64.b64decode(image_input)
        img = Image.open(io.BytesIO(raw)).convert("RGB")

    # Pre-resize in PIL's C path so the HF processor doesn't burn CPU on
    # a multi-thousand-px scan it would just downscale anyway.
    w, h = img.size
    longest = max(w, h)
    if longest > MAX_IMAGE_EDGE:
        scale = MAX_IMAGE_EDGE / longest
        img = img.resize((int(w * scale), int(h * scale)), Image.BILINEAR)
    return img


def _build_inputs(job_input: dict[str, Any]):
    """Returns (images_arg_for_processor, processor_kwargs)."""
    mode = job_input.get("mode", "plain")
    kwargs: dict[str, Any] = {}

    if mode == "multi":
        srcs = job_input.get("images") or []
        if not srcs:
            raise ValueError("mode=multi requires 'images' list")
        imgs = [_fetch_image(s) for s in srcs]
        kwargs["multi_page"] = True
        return imgs, kwargs

    if "image" not in job_input:
        raise ValueError("missing required field 'image' (URL or base64)")
    img = _fetch_image(job_input["image"])

    if mode == "plain":
        return img, kwargs
    if mode == "format":
        kwargs["format"] = True
        return img, kwargs
    if mode == "box":
        box = job_input.get("box")
        if not box or len(box) != 4:
            raise ValueError("mode=box requires 'box': [x1, y1, x2, y2]")
        kwargs["box"] = box
        return img, kwargs
    if mode == "color":
        color = job_input.get("color")
        if not color:
            raise ValueError("mode=color requires 'color' (e.g. 'red')")
        kwargs["color"] = color
        return img, kwargs
    if mode == "crop":
        kwargs["crop_to_patches"] = True
        kwargs["max_patches"] = int(job_input.get("max_patches", 5))
        return img, kwargs

    raise ValueError(f"unknown mode: {mode!r}")


def handler(event: dict[str, Any]) -> dict[str, Any]:
    try:
        t0 = time.perf_counter()
        _load_model()
        job_input = event.get("input") or {}
        mode = job_input.get("mode", "plain")
        max_new_tokens = int(job_input.get("max_new_tokens", 4096))

        imgs_arg, proc_kwargs = _build_inputs(job_input)
        t_img = time.perf_counter()

        inputs = _processor(imgs_arg, return_tensors="pt", **proc_kwargs).to("cuda")
        t_pre = time.perf_counter()

        with torch.inference_mode():
            output_ids = _model.generate(
                **inputs,
                do_sample=False,
                tokenizer=_processor.tokenizer,
                stop_strings="<|im_end|>",
                max_new_tokens=max_new_tokens,
            )
        torch.cuda.synchronize()
        t_gen = time.perf_counter()

        new_tokens = output_ids[:, inputs["input_ids"].shape[1]:]
        text = _processor.decode(new_tokens[0], skip_special_tokens=True)

        n_out = int(new_tokens.shape[1])
        gen_s = t_gen - t_pre
        tok_per_s = n_out / gen_s if gen_s > 0 else 0.0
        print(
            f"[timing] img={t_img-t0:.2f}s preprocess={t_pre-t_img:.2f}s "
            f"generate={gen_s:.2f}s out_tokens={n_out} ({tok_per_s:.1f} tok/s) "
            f"mode={mode}",
            flush=True,
        )

        return {
            "text": text,
            "mode": mode,
            "timing": {
                "image_decode_s": round(t_img - t0, 3),
                "preprocess_s": round(t_pre - t_img, 3),
                "generate_s": round(gen_s, 3),
                "output_tokens": n_out,
                "tokens_per_s": round(tok_per_s, 1),
            },
        }

    except Exception as e:
        print("[handler] error:", e, flush=True)
        traceback.print_exc()
        return {"error": str(e), "trace": traceback.format_exc()}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
