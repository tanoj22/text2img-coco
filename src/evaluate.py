"""CLIP score, FID and Inception Score for generated and real COCO images.

CLIP score: torchmetrics.multimodal.CLIPScore with
openai/clip-vit-base-patch16, loaded once and placed on CUDA when that
device is available. Scores are 100 times the cosine similarity, clamped
at 0, so they fall between 0 and 100.

FID and Inception Score (torchmetrics, Inception v3 weights from
torch-fidelity): a run is the 500 images generated for data/fid_prompts.csv,
saved as <run folder>/<prompt_id>.png. FID compares them with the 1,500
subset images that are not in the FID prompt set, so no reference image
shares a caption with a generated one. The 500 real images for the same
captions, scored the same way, give the best FID reachable at N = 500.
Each run writes one CSV to outputs/fid_scores/ and its per-image CLIP
scores to outputs/clip_per_image/, so teammates never edit the same file.

Usage (from the repo root):
    python src/evaluate.py                       # CLIP baseline for data/prompts.csv
    python src/evaluate.py --fid-reference       # FID/IS/CLIP of the 500 real images
    python src/evaluate.py --fid outputs/<run>   # FID/IS/CLIP of one generated run
"""

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchmetrics.multimodal.clip_score import CLIPScore

try:
    from logger import COLUMNS, LOG_PATH
except ImportError:
    from .logger import COLUMNS, LOG_PATH

ROOT = Path(__file__).resolve().parent.parent
MODEL_NAME = "openai/clip-vit-base-patch16"
REAL_SCORES_PATH = ROOT / "outputs" / "real_clip_scores.csv"
PROMPT_COLUMNS = ["prompt_id", "image_id", "prompt", "category", "real_image_path"]
SUBSET_PATH = ROOT / "data" / "subset.csv"
FID_PROMPTS_PATH = ROOT / "data" / "fid_prompts.csv"
FID_SCORES_DIR = ROOT / "outputs" / "fid_scores"
CLIP_PER_IMAGE_DIR = ROOT / "outputs" / "clip_per_image"
REAL_REFERENCE_RUN = "real_coco"
IMAGE_SIZE = 512
BATCH_SIZE = 50
IS_SPLITS = 10
FID_COLUMNS = ["run", "image_dir", "n_images", "n_reference", "fid", "is_mean", "is_std",
               "clip_mean", "device", "scored_on"]

_metric = None
_device = None


def _get_metric() -> CLIPScore:
    """Load CLIPScore once. Later calls reuse the same module."""
    global _metric, _device
    if _metric is None:
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _metric = CLIPScore(model_name_or_path=MODEL_NAME).to(_device)
        _metric.eval()
    return _metric


def _image_tensor(image: Image.Image) -> torch.Tensor:
    """RGB uint8 tensor shaped (C, H, W), which CLIPScore expects."""
    rgb = image.convert("RGB")
    array = np.array(rgb, dtype=np.uint8)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"expected an RGB image, got shape {array.shape}")
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def _resolve(path: str) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    from_cwd = Path.cwd() / candidate
    if from_cwd.is_file():
        return from_cwd
    return ROOT / candidate


def _is_blank(value) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == "" or value.strip().lower() == "none"
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def clip_score(image: Image.Image, prompt: str) -> float:
    """Score one image against one prompt. Higher means a closer match."""
    metric = _get_metric()
    metric.reset()
    tensor = _image_tensor(image).to(_device)
    # forward() would run CLIP twice because CLIPScore sets full_state_update.
    with torch.no_grad():
        metric.update(tensor, prompt)
        value = metric.compute()
    metric.reset()
    return float(value.detach().cpu())


def score_log(log_path: str = LOG_PATH) -> pd.DataFrame:
    """Fill clip_score for every log row that does not have one yet."""
    path = _resolve(log_path)
    if not path.is_file():
        raise FileNotFoundError(f"generation log not found: {path}")

    df = pd.read_csv(path)
    if list(df.columns) != COLUMNS:
        raise ValueError(f"log columns must be {COLUMNS}, found {list(df.columns)}")

    for index, row in df.iterrows():
        if not _is_blank(row["clip_score"]):
            continue
        image_path = _resolve(str(row["image_path"]))
        with Image.open(image_path) as image:
            df.at[index, "clip_score"] = clip_score(image, str(row["prompt"]))

    df.to_csv(path, index=False)
    return df


def real_image_baseline(prompts_csv: str = "data/prompts.csv") -> pd.DataFrame:
    """Score each real COCO image against its caption and save the CSV."""
    path = _resolve(prompts_csv)
    prompts = pd.read_csv(path)
    missing = [col for col in PROMPT_COLUMNS if col not in prompts.columns]
    if missing:
        raise ValueError(f"{path} is missing columns {missing}")

    rows = []
    for _, row in prompts.iterrows():
        image_path = _resolve(str(row["real_image_path"]))
        with Image.open(image_path) as image:
            score = clip_score(image, str(row["prompt"]))
        rows.append({
            "prompt_id": row["prompt_id"],
            "image_id": row["image_id"],
            "prompt": row["prompt"],
            "category": row["category"],
            "real_image_path": row["real_image_path"],
            "clip_score": score,
        })

    scores = pd.DataFrame(rows)
    REAL_SCORES_PATH.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(REAL_SCORES_PATH, index=False)
    print(f"wrote {len(scores)} scores to {REAL_SCORES_PATH}")
    return scores


def _load_fid_prompts() -> pd.DataFrame:
    path = FID_PROMPTS_PATH
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; run python src/make_prompts.py --fid")
    prompts = pd.read_csv(path)
    missing = [col for col in PROMPT_COLUMNS if col not in prompts.columns]
    if missing:
        raise ValueError(f"{path} is missing columns {missing}")
    return prompts


def _reference_paths(prompts: pd.DataFrame) -> list:
    """Subset images whose captions are not in the FID prompt set."""
    subset = pd.read_csv(SUBSET_PATH)
    rest = subset[~subset["image_id"].isin(prompts["image_id"])]
    paths = [_resolve(str(p)) for p in rest["processed_path"]]
    absent = [p for p in paths if not p.is_file()]
    if absent:
        raise FileNotFoundError(f"{len(absent)} reference images missing, first: {absent[0]}")
    return paths


def _batches(paths: list):
    """uint8 tensors shaped (B, 3, 512, 512)."""
    for start in range(0, len(paths), BATCH_SIZE):
        tensors = []
        for path in paths[start:start + BATCH_SIZE]:
            with Image.open(path) as image:
                rgb = image.convert("RGB")
                if rgb.size != (IMAGE_SIZE, IMAGE_SIZE):
                    rgb = rgb.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC)
                tensors.append(_image_tensor(rgb))
        yield torch.stack(tensors)


def fid_and_is(image_paths: list, reference_paths: list) -> dict:
    """FID against the reference images, and Inception Score of image_paths."""
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.inception import InceptionScore

    # FID needs float64, which MPS lacks, so the fallback is CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fid = FrechetInceptionDistance(feature=2048).to(device)
    inception = InceptionScore(splits=IS_SPLITS).to(device)
    with torch.no_grad():
        for batch in _batches(reference_paths):
            fid.update(batch.to(device), real=True)
        for batch in _batches(image_paths):
            batch = batch.to(device)
            fid.update(batch, real=False)
            inception.update(batch)
        fid_value = float(fid.compute())
        # InceptionScore shuffles images into splits; a fixed seed makes it repeatable.
        torch.manual_seed(0)
        is_mean, is_std = (float(v) for v in inception.compute())
    return {"fid": fid_value, "is_mean": is_mean, "is_std": is_std, "device": device.type}


def score_image_set(run: str, image_dir: str, image_paths: list, prompts: pd.DataFrame) -> pd.DataFrame:
    """FID, IS and mean CLIP for one set of 500 images; writes outputs/fid_scores/<run>.csv."""
    reference = _reference_paths(prompts)
    print(f"{run}: {len(image_paths)} images vs {len(reference)} reference images")
    scores = fid_and_is(image_paths, reference)

    clips = []
    for path, prompt in zip(image_paths, prompts["prompt"]):
        with Image.open(path) as image:
            clips.append(clip_score(image, str(prompt)))

    row = pd.DataFrame([{
        "run": run,
        "image_dir": image_dir,
        "n_images": len(image_paths),
        "n_reference": len(reference),
        "fid": round(scores["fid"], 3),
        "is_mean": round(scores["is_mean"], 3),
        "is_std": round(scores["is_std"], 3),
        "clip_mean": round(float(np.mean(clips)), 3),
        "device": scores["device"],
        "scored_on": date.today().isoformat(),
    }], columns=FID_COLUMNS)
    FID_SCORES_DIR.mkdir(parents=True, exist_ok=True)
    out = FID_SCORES_DIR / f"{run}.csv"
    row.to_csv(out, index=False)

    # Per-image CLIP, for the per-category alignment analysis.
    CLIP_PER_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    per_image = prompts[["prompt_id", "category"]].copy()
    per_image["clip_score"] = np.round(clips, 3)
    per_image_out = CLIP_PER_IMAGE_DIR / f"{run}.csv"
    per_image.to_csv(per_image_out, index=False)

    print(row.drop(columns=["image_dir"]).to_string(index=False))
    print(f"wrote {out.relative_to(ROOT)} and {per_image_out.relative_to(ROOT)}")
    return row


def score_fid_run(run_dir: str, run: str = None) -> pd.DataFrame:
    """Score a generated run: <run_dir>/<prompt_id>.png for every FID prompt."""
    prompts = _load_fid_prompts()
    folder = _resolve(run_dir)
    paths = [folder / f"{pid}.png" for pid in prompts["prompt_id"]]
    absent = [p.name for p in paths if not p.is_file()]
    if absent:
        raise FileNotFoundError(
            f"{len(absent)} of {len(paths)} images missing in {folder}, first: {absent[:5]}"
        )
    try:
        image_dir = folder.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        image_dir = folder.as_posix()
    return score_image_set(run or folder.name, image_dir, paths, prompts)


def score_fid_reference() -> pd.DataFrame:
    """Score the 500 real images behind the FID prompts, the best case at N = 500."""
    prompts = _load_fid_prompts()
    paths = [_resolve(str(p)) for p in prompts["real_image_path"]]
    return score_image_set(REAL_REFERENCE_RUN, "data/processed", paths, prompts)


def main():
    parser = argparse.ArgumentParser(description="CLIP, FID and Inception Score evaluation")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--fid", metavar="RUN_DIR", help="score a generated run folder")
    group.add_argument("--fid-reference", action="store_true",
                       help="score the 500 real images for the FID prompts")
    parser.add_argument("--name", help="run name for --fid (default: folder name)")
    args = parser.parse_args()

    if args.fid:
        score_fid_run(args.fid, args.name)
    elif args.fid_reference:
        score_fid_reference()
    else:
        scores = real_image_baseline()
        mean_score = float(scores["clip_score"].mean())
        print(f"mean CLIP score: {mean_score:.4f}")


if __name__ == "__main__":
    main()
