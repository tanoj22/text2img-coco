"""
Run SD 1.5 generations over a prompt CSV and log every image.

Milestone 3 runs (500 FID prompts, one folder per run). Run names follow
<scheduler>_s<steps>_<spacing>_cfg<scale>, plus "_penult" for penultimate-layer
embeddings, because notebooks/evaluation.ipynb reads the settings from the name:
  python src/run_experiment.py --prompts data/fid_prompts.csv --run-name ddim_s30_trailing_cfg7.5 \
      --scheduler ddim --steps 30 --spacing trailing --cfg 7.5
  python src/run_experiment.py --prompts data/fid_prompts.csv --run-name ddim_s30_trailing_cfg7.5_penult \
      --scheduler ddim --steps 30 --spacing trailing --cfg 7.5 --embedding penultimate

Milestone 2 usage still works unchanged:
  python src/run_experiment.py --scheduler ddim --steps 30 --cfg 7.5
  python src/run_experiment.py --sweep cfg
  python src/run_experiment.py --sweep schedule

Output paths:
  with --run-name:  outputs/<run-name>/<prompt_id>.png
  without:          logger.image_path_for(...), plus a "_clipskip2" folder
                    suffix for --embedding penultimate so runs never mix

Resume: an image is skipped when its png exists AND its image_path is already
in outputs/generation_log.csv. If the png exists but was never logged (for
example a crash between save and log), it is regenerated and logged.
Image paths do not encode the seed, so do not mix seeds in one folder.

Paths in logger.py are relative, so this script switches to the repo root
before doing anything. It can be launched from any directory.
"""
import argparse
import csv
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROMPTS = ROOT / "data" / "prompts.csv"

SWEEPS = {
    "cfg": [("ddim", 30, "leading", cfg) for cfg in (1.0, 4.0, 7.5, 12.0)],
    "schedule": [
        (sched, steps, "leading", 7.5)
        for sched in ("ddim", "euler", "dpmpp_karras")
        for steps in (20, 30, 50)
    ]
    + [("ddim", 30, "trailing", 7.5), ("ddim", 30, "linspace", 7.5)],
}


def parse_args():
    p = argparse.ArgumentParser(description="Text-to-image generation experiments")
    p.add_argument("--scheduler", choices=["ddim", "euler", "dpmpp_karras"])
    p.add_argument("--steps", type=int)
    p.add_argument("--spacing", default="leading", choices=["leading", "trailing", "linspace"])
    p.add_argument("--cfg", type=float)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--embedding", default="final", choices=["final", "penultimate"],
                   help="CLIP layer for conditioning: final (default) or penultimate (clip skip 2)")
    p.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS,
                   help="CSV with prompt_id and prompt columns")
    p.add_argument("--run-name", help="save images to outputs/<run-name>/<prompt_id>.png")
    p.add_argument("--sweep", choices=sorted(SWEEPS))
    args = p.parse_args()
    if args.sweep is None:
        missing = [n for n in ("scheduler", "steps", "cfg") if getattr(args, n) is None]
        if missing:
            p.error("without --sweep these are required: " + ", ".join("--" + m for m in missing))
    elif args.run_name:
        p.error("--run-name holds one config, so it cannot be combined with --sweep")
    return args


def read_prompts(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [(row["prompt_id"], row["prompt"]) for row in csv.DictReader(f)]


def logged_image_paths(log_path):
    if not Path(log_path).exists():
        return set()
    with open(log_path, newline="", encoding="utf-8") as f:
        return {row["image_path"] for row in csv.DictReader(f)}


def image_path(logger, run_name, scheduler, steps, spacing, cfg, embedding, prompt_id):
    if run_name:
        folder = Path("outputs") / run_name
        folder.mkdir(parents=True, exist_ok=True)
        return f"{folder.as_posix()}/{prompt_id}.png"
    path = logger.image_path_for(scheduler, steps, spacing, cfg, prompt_id)
    if embedding == "final":
        return path
    folder, name = path.rsplit("/", 1)
    folder = f"{folder}_clipskip2"
    Path(folder).mkdir(parents=True, exist_ok=True)
    return f"{folder}/{name}"


def run_config(scheduler, steps, spacing, cfg, seed, embedding, run_name, prompts, done):
    import logger
    from pipeline import generate  # imported here so a fully resumed run never loads the model

    label = run_name or f"{scheduler} s{steps} {spacing} cfg{cfg} {embedding}"
    total = len(prompts)
    for i, (prompt_id, prompt) in enumerate(prompts, 1):
        path = image_path(logger, run_name, scheduler, steps, spacing, cfg, embedding, prompt_id)
        if Path(path).exists() and path in done:
            print(f"[{label}] {i}/{total} {prompt_id} skipped")
            continue

        image, time_sec = generate(
            prompt, scheduler=scheduler, steps=steps, spacing=spacing,
            cfg=cfg, seed=seed, embedding=embedding,
        )
        image.save(path)
        logger.log_generation({
            "prompt_id": prompt_id,
            "prompt": prompt,
            "seed": seed,
            "scheduler": scheduler,
            "steps": steps,
            "spacing": spacing,
            "cfg": cfg,
            "time_sec": round(time_sec, 3),
            "clip_score": None,
            "image_path": path,
        })
        done.add(path)
        print(f"[{label}] {i}/{total} {prompt_id} generated in {time_sec:.2f}s")


def main():
    args = parse_args()
    prompts_path = args.prompts.resolve()
    os.chdir(ROOT)

    import logger

    prompts = read_prompts(prompts_path)
    configs = SWEEPS[args.sweep] if args.sweep else [(args.scheduler, args.steps, args.spacing, args.cfg)]
    done = logged_image_paths(logger.LOG_PATH)

    print(f"{len(prompts)} prompts x {len(configs)} configs, seed {args.seed}, embedding {args.embedding}")
    for scheduler, steps, spacing, cfg in configs:
        run_config(scheduler, steps, spacing, float(cfg), args.seed, args.embedding,
                   args.run_name, prompts, done)
    print(f"done. log: {logger.LOG_PATH}")


if __name__ == "__main__":
    main()
