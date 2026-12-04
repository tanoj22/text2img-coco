"""
Generate the 500 FID prompts with a second model (SD 2.1 base) for the
Milestone 3 model comparison.

Same protocol as the SD 1.5 baseline (ddim_s30_trailing_cfg7.5): the captions
in data/fid_prompts.csv, seed 42, 512x512, DDIM 30 steps with trailing
spacing, CFG 7.5, one image per prompt saved as <run folder>/<prompt_id>.png.
Only the model changes.

SD 2.1 base conditions on OpenCLIP ViT-H/14 (77 x 1024) instead of CLIP
ViT-L/14 (77 x 768). Its checkpoint already drops the last transformer layer
of that encoder, so the last hidden state from embed.encode() is exactly the
conditioning SD 2.1 was trained on. Prompts go through embed.encode() as in
run_local.py, and the schedulers come from pipeline.SCHEDULERS, so nothing but
the weights differs from the SD 1.5 runs.

stabilityai/stable-diffusion-2-1-base is no longer public on the Hugging Face
Hub, so the weights are loaded from sd2-community/stable-diffusion-2-1-base,
an unchanged copy of the same diffusers checkpoint.

Runs on Apple Silicon (MPS), CUDA or CPU. pipeline.py is CUDA only, so this
script loads its own pipeline like run_local.py does. The initial noise comes
from a CPU generator seeded with --seed. Images are logged through logger.py
to a separate CSV so they never mix with the SD 1.5 rows in
outputs/generation_log.csv.

Outputs:
  outputs/<run-name>/<prompt_id>.png
  outputs/<model>_<device>_log.csv    same columns as outputs/generation_log.csv
  outputs/<model>_<device>_run.log    device, versions and per-image timings

Usage (from any directory):
  python src/run_model.py --limit 2      # quick check on the first 2 prompts
  python src/run_model.py                # all 500 prompts, resumes if stopped
  python src/evaluate.py --fid outputs/sd21_ddim_s30_trailing_cfg7.5
"""
import argparse
import logging
import os
import platform
import sys
import time
from pathlib import Path

import diffusers
import torch
import transformers
from diffusers import StableDiffusionPipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import logger  # noqa: E402
from embed import MAX_LEN, encode  # noqa: E402
from generate import IMG_SIZE  # noqa: E402
from generate import MODEL_ID as SD15_ID  # noqa: E402
from pipeline import SCHEDULERS  # noqa: E402
from run_experiment import logged_image_paths, read_prompts  # noqa: E402

# name -> (Hub id, run-name prefix, text embedding width)
MODELS = {
    "sd21": ("sd2-community/stable-diffusion-2-1-base", "sd21_", 1024),
    # sd15 is only for same-machine checks: its prefix keeps it out of the
    # CUDA baseline's folder, ddim_s30_trailing_cfg7.5
    "sd15": (SD15_ID, "sd15_", 768),
}
DEFAULT_PROMPTS = ROOT / "data" / "fid_prompts.csv"

log = logging.getLogger("run_model")


def pick_device():
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    if torch.cuda.is_available():
        return "cuda", torch.float16
    return "cpu", torch.float32


def sync(device):
    if device == "mps":
        torch.mps.synchronize()
    elif device == "cuda":
        torch.cuda.synchronize()


def load_pipe(model_id, device, dtype):
    variant = "fp16" if dtype == torch.float16 else None
    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
        variant=variant,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    ).to(device)
    pipe.enable_attention_slicing()
    pipe.set_progress_bar_config(disable=True)
    return pipe


def setup_logging(path):
    fmt = logging.Formatter("%(asctime)s  %(message)s", "%Y-%m-%d %H:%M:%S")
    log.setLevel(logging.INFO)
    for handler in (logging.FileHandler(path, mode="a", encoding="utf-8"), logging.StreamHandler()):
        handler.setFormatter(fmt)
        log.addHandler(handler)


def parse_args():
    p = argparse.ArgumentParser(description="Generate the FID prompts with a second model")
    p.add_argument("--model", choices=sorted(MODELS), default="sd21")
    p.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    p.add_argument("--scheduler", choices=sorted(SCHEDULERS), default="ddim")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--spacing", choices=["leading", "trailing", "linspace"], default="trailing")
    p.add_argument("--cfg", type=float, default=7.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--run-name", help="default: <prefix><scheduler>_s<steps>_<spacing>_cfg<cfg>")
    p.add_argument("--limit", type=int, default=None, help="only the first N prompts")
    return p.parse_args()


def main():
    args = parse_args()
    prompts_path = args.prompts.resolve()
    os.chdir(ROOT)  # logger and evaluate use paths relative to the repo root

    model_id, prefix, width = MODELS[args.model]
    run_name = args.run_name or f"{prefix}{args.scheduler}_s{args.steps}_{args.spacing}_cfg{args.cfg}"
    device, dtype = pick_device()
    out_dir = Path("outputs") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.model}_{device}"
    log_csv = f"outputs/{tag}_log.csv"
    setup_logging(f"outputs/{tag}_run.log")
    logger.LOG_PATH = log_csv  # log_generation reads this at call time

    prompts = read_prompts(prompts_path)[: args.limit]
    done = logged_image_paths(log_csv)

    log.info("=" * 70)
    log.info(f"model={model_id} run={run_name} prompts={len(prompts)} seed={args.seed} "
             f"{args.scheduler} s{args.steps} {args.spacing} cfg{args.cfg:g}")
    log.info(f"device={device} dtype={str(dtype).replace('torch.', '')} machine={platform.machine()} "
             f"torch={torch.__version__} diffusers={diffusers.__version__} "
             f"transformers={transformers.__version__}")

    t_load = time.perf_counter()
    pipe = load_pipe(model_id, device, dtype)
    cls, extra = SCHEDULERS[args.scheduler]
    pipe.scheduler = cls.from_config(pipe.scheduler.config, timestep_spacing=args.spacing, **extra)
    log.info(f"loaded in {time.perf_counter() - t_load:.1f}s, "
             f"text encoder {pipe.text_encoder.config.num_hidden_layers} layers x "
             f"{pipe.text_encoder.config.hidden_size}, prediction={pipe.scheduler.config.prediction_type}")

    def embed(texts):
        hidden, _ = encode(texts, pipe.tokenizer, pipe.text_encoder)
        assert hidden.shape[1:] == (MAX_LEN, width), hidden.shape
        return hidden.to(device, dtype)

    neg = embed([""])
    times = []
    for i, (prompt_id, prompt) in enumerate(prompts, 1):
        image_path = (out_dir / f"{prompt_id}.png").as_posix()
        if Path(image_path).exists() and image_path in done:
            continue

        generator = torch.Generator("cpu").manual_seed(args.seed)
        sync(device)
        t0 = time.perf_counter()
        image = pipe(
            prompt_embeds=embed([prompt]),
            negative_prompt_embeds=neg,
            height=IMG_SIZE,
            width=IMG_SIZE,
            num_inference_steps=args.steps,
            guidance_scale=args.cfg,
            generator=generator,
        ).images[0]
        sync(device)
        secs = time.perf_counter() - t0

        if image.getextrema() == ((0, 0), (0, 0), (0, 0)):
            raise RuntimeError(f"{prompt_id} decoded to a black image (fp16 overflow?)")
        image.save(image_path)
        logger.log_generation({
            "prompt_id": prompt_id,
            "prompt": prompt,
            "seed": args.seed,
            "scheduler": args.scheduler,
            "steps": args.steps,
            "spacing": args.spacing,
            "cfg": args.cfg,
            "time_sec": round(secs, 3),
            "clip_score": None,
            "image_path": image_path,
        })
        done.add(image_path)
        times.append(secs)
        eta = (len(prompts) - i) * sum(times) / len(times) / 60
        log.info(f"[{run_name}] {i}/{len(prompts)} {prompt_id} {secs:6.2f}s  eta {eta:5.1f} min")

    if times:
        log.info(f"generated {len(times)} images in {sum(times) / 60:.1f} min, "
                 f"mean {sum(times) / len(times):.2f}s/image")
    log.info(f"done. images: {out_dir}  log: {log_csv}")


if __name__ == "__main__":
    main()
