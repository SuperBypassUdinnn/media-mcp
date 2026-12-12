from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

MODEL_ID = "microsoft/Florence-2-base"

PROMPT_MAP = {
    "brief": "<CAPTION>",
    "detailed": "<DETAILED_CAPTION>",
    "more_detailed": "<MORE_DETAILED_CAPTION>",
}


def _resize_image_if_needed(img, max_dim: int = 1024):
    from PIL import Image

    w, h = img.size
    if max(w, h) > max_dim:
        scale = max_dim / max(w, h)
        new_w, new_h = int(w * scale), int(h * scale)
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return img


def run_caption(
    image_path: Path,
    out_json: Path,
    detail: str = "detailed",
) -> dict:
    import torch
    from PIL import Image
    from transformers import AutoModelForCausalLM, AutoProcessor

    t0 = time.monotonic()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        try:
            free_bytes, _total = torch.cuda.mem_get_info()
            # Florence-2-base fp16 peaks at ~2.05 GiB (Task 1 spike) plus
            # beam-search workspace: below 2.5 GiB free, a CUDA attempt is
            # doomed, so go straight to CPU instead of OOM-ing mid-inference.
            if free_bytes < int(2.5 * 1024**3):
                device = "cpu"
        except (TypeError, ValueError, RuntimeError):
            device = "cpu"

    img = Image.open(image_path).convert("RGB")
    img = _resize_image_if_needed(img, max_dim=1024)

    torch_dtype = torch.float16 if device == "cuda" else torch.float32

    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)

    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
        ).to(device)
    except torch.cuda.OutOfMemoryError:
        if device == "cuda":
            torch.cuda.empty_cache()
            device = "cpu"
            torch_dtype = torch.float32
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_ID,
                trust_remote_code=True,
                torch_dtype=torch_dtype,
                low_cpu_mem_usage=True,
            ).to("cpu")
        else:
            raise

    task_prompt = PROMPT_MAP.get(detail, "<DETAILED_CAPTION>")

    def _to_device(inputs, dev: str, dtype: torch.dtype):
        res = {}
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                if v.is_floating_point():
                    res[k] = v.to(dev, dtype=dtype)
                else:
                    res[k] = v.to(dev)
            else:
                res[k] = v
        return res

    def _infer(dev: str, dtype: torch.dtype) -> str:
        raw_inputs = processor(text=task_prompt, images=img, return_tensors="pt")
        inputs = _to_device(raw_inputs, dev, dtype)
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=512,
            do_sample=False,
            num_beams=3,
        )
        generated_text = processor.batch_decode(
            generated_ids, skip_special_tokens=False
        )[0]
        parsed_answer = processor.post_process_generation(
            generated_text, task=task_prompt, image_size=(img.width, img.height)
        )
        ans = parsed_answer.get(task_prompt, generated_text)
        if isinstance(ans, str):
            return ans.strip()
        return str(ans).strip()

    try:
        description = _infer(device, torch_dtype)
    except torch.cuda.OutOfMemoryError:
        if device == "cuda":
            torch.cuda.empty_cache()
            device = "cpu"
            torch_dtype = torch.float32
            model.to("cpu")
            description = _infer("cpu", torch_dtype)
        else:
            raise

    elapsed_s = round(time.monotonic() - t0, 3)

    result = {
        "description": description,
        "engine": MODEL_ID,
        "rung": "gpu" if device.startswith("cuda") else "cpu",
        "elapsed_s": elapsed_s,
        "model": MODEL_ID,
        "detail": detail,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Florence-2 image captioning runner")
    parser.add_argument("image_path", type=Path, help="Input image file path")
    parser.add_argument("out_json", type=Path, help="Output JSON destination path")
    parser.add_argument(
        "--detail",
        choices=["brief", "detailed", "more_detailed"],
        default="detailed",
        help="Caption detail level",
    )
    args = parser.parse_args(argv)

    try:
        run_caption(args.image_path, args.out_json, detail=args.detail)
        return 0
    except Exception as err:  # noqa: BLE001 - report every failure via stderr
        print(f"caption.py error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
