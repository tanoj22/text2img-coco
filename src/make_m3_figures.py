"""
Model comparison figures and tables for Milestone 3: SD 1.5 vs SD 2.1 base.

Both runs use the 500 captions in data/fid_prompts.csv with the baseline
settings (seed 42, 512x512, DDIM 30 steps, trailing spacing, CFG 7.5).
Inputs are the score files src/evaluate.py writes:
  outputs/fid_scores/<run>.csv        FID, IS, mean CLIP
  outputs/clip_per_image/<run>.csv    CLIP score of every image
plus the generation logs for timing.

Writes:
  report/figures/m3_fid_vs_clip.png             FID vs CLIP for every scored run
  report/figures/m3_alignment_supercategory.png  real vs SD 1.5 CLIP per supercategory
  report/figures/m3_model_metrics.png         FID, IS and CLIP for real / SD 1.5 / SD 2.1
  report/figures/m3_model_supercategory.png   CLIP gap to real images per supercategory
  report/figures/m3_model_side_by_side.png    real | SD 1.5 | SD 2.1 for 12 prompts
  report/figures/m3_model_summary.csv         the numbers behind the figures
  report/figures/m3_side_by_side_prompts.csv  the 12 prompts in the grid
  outputs/tables/model_clip_by_supercategory.csv
  outputs/tables/model_clip_by_category.csv

The side-by-side grid takes one prompt per COCO supercategory, the first one in
prompt order, so the examples are not picked by score. Generated PNGs are
gitignored, and the SD 1.5 baseline images were made on a teammate's CUDA GPU.
The SD 1.5 column is therefore regenerated on this machine for these 12 prompts
with the same CPU-seeded starting noise as the SD 2.1 images, so each row
differs only in the model:
  python src/make_m3_figures.py --write-prompts
  python src/run_model.py --model sd15 --prompts report/figures/m3_side_by_side_prompts.csv
  python src/make_m3_figures.py

Usage (from any directory):
  python src/make_m3_figures.py
"""
import argparse
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

OUT = ROOT / "outputs"
FIG = ROOT / "report" / "figures"
TABLES = OUT / "tables"

REAL = "real_coco"
SD15 = "ddim_s30_trailing_cfg7.5"        # CUDA baseline, scored by a teammate
SD21 = "sd21_ddim_s30_trailing_cfg7.5"   # this comparison, Apple M4
SD15_LOCAL = "sd15_ddim_s30_trailing_cfg7.5"  # SD 1.5 for the grid prompts, Apple M4
SIDE_PROMPTS = FIG / "m3_side_by_side_prompts.csv"

LABEL = {REAL: "Real COCO", SD15: "SD 1.5", SD21: "SD 2.1 base"}
COLOR = {REAL: "#8c8c8c", SD15: "#257de0", SD21: "#f47230"}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK, "xtick.color": INK_2, "ytick.color": INK_2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "text.color": INK, "figure.dpi": 150,
})


def prompts():
    p = pd.read_csv(ROOT / "data" / "fid_prompts.csv")
    sub = pd.read_csv(ROOT / "data" / "subset.csv")[["image_id", "supercategory"]]
    return p.merge(sub, on="image_id", how="left")


def side_prompts(p):
    return p.drop_duplicates("supercategory").sort_values("prompt_id").reset_index(drop=True)


def scores():
    rows = [pd.read_csv(OUT / "fid_scores" / f"{r}.csv") for r in (REAL, SD15, SD21)]
    return pd.concat(rows, ignore_index=True).set_index("run")


def paired(p):
    """One row per prompt: CLIP of the real image, SD 1.5 and SD 2.1."""
    df = p[["prompt_id", "category", "supercategory"]].copy()
    for run in (REAL, SD15, SD21):
        clip = pd.read_csv(OUT / "clip_per_image" / f"{run}.csv")[["prompt_id", "clip_score"]]
        df = df.merge(clip.rename(columns={"clip_score": run}), on="prompt_id")
    if len(df) != 500:
        raise RuntimeError(f"expected 500 paired prompts, got {len(df)}")
    df["diff"] = df[SD21] - df[SD15]
    return df


def seconds_per_image(log_name, folder):
    path = OUT / log_name
    if not path.is_file():
        return np.nan, 0
    log = pd.read_csv(path)
    log = log[log["image_path"].str.startswith(f"outputs/{folder}/")]
    return float(log["time_sec"].mean()), len(log)


def by_group(df, level):
    g = df.groupby(level)
    out = pd.DataFrame({
        "n": g.size(),
        "real": g[REAL].mean(),
        "sd15": g[SD15].mean(),
        "sd21": g[SD21].mean(),
        "sd21_minus_sd15": g["diff"].mean(),
        "se": g["diff"].std() / np.sqrt(g.size()),
        "sd21_better_pct": g["diff"].apply(lambda d: 100 * (d > 0).mean()),
    })
    out["sd15_gap"] = out["sd15"] - out["real"]
    out["sd21_gap"] = out["sd21"] - out["real"]
    return out.sort_values("sd21_minus_sd15")


def summary(sc, df):
    t21, n21 = seconds_per_image("sd21_mps_log.csv", SD21)
    t15, n15 = seconds_per_image("sd15_mps_log.csv", SD15_LOCAL)
    d = df["diff"]
    rows = []
    for run, secs, n_t in ((REAL, np.nan, 0), (SD15, t15, n15), (SD21, t21, n21)):
        r = sc.loc[run]
        rows.append({
            "run": run, "model": LABEL[run], "n_images": int(r.n_images), "fid": r.fid,
            "fid_vs_real": r.fid - sc.loc[REAL, "fid"], "is_mean": r.is_mean, "is_std": r.is_std,
            "clip_mean": r.clip_mean, "clip_vs_real": r.clip_mean - sc.loc[REAL, "clip_mean"],
            "scored_on": r.device, "m4_sec_per_image": secs, "m4_timed_images": n_t,
        })
    out = pd.DataFrame(rows)
    paired_row = {
        "clip_diff_sd21_minus_sd15": d.mean(), "clip_diff_se": d.std() / np.sqrt(len(d)),
        "sd21_better_pct": 100 * (d > 0).mean(), "n_pairs": len(d),
    }
    return out, paired_row


# ---------------------------------------------------------------- figures


def fig_metrics(sm):
    runs = [REAL, SD15, SD21]
    sm = sm.set_index("run").loc[runs]
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.5))
    panels = [("fid", "FID, lower is better", "{:.1f}"),
              ("is_mean", "Inception Score (± std, 10 splits)", "{:.1f}"),
              ("clip_mean", "Mean CLIP score (ViT-B/16)", "{:.2f}")]
    x = np.arange(len(runs))
    for ax, (col, title, fmt) in zip(axes, panels):
        vals = sm[col].to_numpy()
        if col == "clip_mean":
            # the differences are under one point on a 0-100 scale, so dots on a zoomed axis
            # instead of bars that would need a truncated baseline
            ax.scatter(x, vals, s=70, color=[COLOR[r] for r in runs], edgecolor="white", lw=1.4, zorder=3)
            ax.set_ylim(vals.min() - 0.6, vals.max() + 0.6)
            ax.set_xlim(-0.5, len(runs) - 0.5)
            for xi, v in zip(x, vals):
                ax.text(xi, v + 0.12, fmt.format(v), ha="center", va="bottom", fontsize=7.8, color=INK)
        else:
            err = sm["is_std"].to_numpy() if col == "is_mean" else np.zeros(len(runs))
            ax.bar(x, vals, width=0.62, color=[COLOR[r] for r in runs], yerr=err if col == "is_mean" else None,
                   error_kw={"ecolor": INK_2, "elinewidth": 0.9, "capsize": 3})
            top = (vals + err).max()
            ax.set_ylim(0, top * 1.16)
            for xi, v, e in zip(x, vals, err):
                ax.text(xi, v + e + top * 0.025, fmt.format(v), ha="center", va="bottom", fontsize=7.8,
                        color=INK)
        ax.set_xticks(x, [LABEL[r] for r in runs])
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG / "m3_model_metrics.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_tradeoff():
    """FID against CLIP for every scored run (section 2.1); SD 1.5 CFG runs joined in CFG order."""
    sc = pd.concat([pd.read_csv(f) for f in sorted((OUT / "fid_scores").glob("*.csv"))]).set_index("run")
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    r = sc.loc[REAL]
    ax.scatter(r.clip_mean, r.fid, marker="*", s=170, color=INK, zorder=4, label="Real COCO (floor at N = 500)")
    cfg = sc[sc.index.str.match(r"^ddim_s30_trailing_cfg[\d.]+$")].copy()
    cfg["cfg"] = cfg.index.str.extract(r"cfg([\d.]+)$", expand=False).astype(float).to_numpy()
    cfg = cfg.sort_values("cfg")
    ax.plot(cfg.clip_mean, cfg.fid, color=COLOR[SD15], lw=2, marker="o", ms=6, mec="white", mew=1.2,
            zorder=3, label="SD 1.5, final layer, CFG 1 / 4 / 7.5 / 12")
    # CFG 7.5 and 12 sit almost on top of each other, so their labels go to opposite sides
    place = {1.0: ((6, 2), "left"), 4.0: ((-7, -10), "right"), 7.5: ((0, -14), "center"), 12.0: ((0, 8), "center")}
    for row in cfg.itertuples():
        offset, ha = place.get(row.cfg, ((4, 6), "left"))
        ax.annotate(f"CFG {row.cfg:g}", (row.clip_mean, row.fid), textcoords="offset points",
                    xytext=offset, fontsize=7, color=INK_2, ha=ha)
    extra = [(f"{SD15.replace('7.5', '7.5_penult')}", "SD 1.5, penultimate layer, CFG 7.5", "#00b894", "s"),
             (SD21, "SD 2.1 base, CFG 7.5", COLOR[SD21], "D")]
    for run, label, color, marker in extra:
        if run in sc.index:
            ax.scatter(sc.loc[run, "clip_mean"], sc.loc[run, "fid"], s=46, marker=marker, color=color,
                       edgecolor="white", lw=1.2, zorder=5, label=label)
            ax.annotate(label.split(",")[0].replace(" base", ""), (sc.loc[run, "clip_mean"], sc.loc[run, "fid"]),
                        textcoords="offset points", xytext=(7, -3), fontsize=7, color=INK_2, ha="left")
    ax.set_xlim(None, sc["clip_mean"].max() + 0.55)
    ax.set_xlabel("mean CLIP score (ViT-B/16), higher = closer to the text")
    ax.set_ylabel("FID (N = 500), lower = more realistic")
    ax.legend(frameon=False, fontsize=7.2, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "m3_fid_vs_clip.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_alignment(p):
    """Real vs SD 1.5 baseline CLIP per supercategory (section 2.2); needs no SD 2.1 scores."""
    df = p[["prompt_id", "supercategory"]].copy()
    for run in (REAL, SD15):
        clip = pd.read_csv(OUT / "clip_per_image" / f"{run}.csv")[["prompt_id", "clip_score"]]
        df = df.merge(clip.rename(columns={"clip_score": run}), on="prompt_id")
    g = df.groupby("supercategory")
    sup = pd.DataFrame({"n": g.size(), REAL: g[REAL].mean(), SD15: g[SD15].mean()})
    sup = sup.assign(gap=sup[SD15] - sup[REAL]).sort_values("gap")
    x = np.arange(len(sup))
    fig, ax = plt.subplots(figsize=(7.6, 2.7))
    for xi, a, b in zip(x, sup[REAL], sup[SD15]):
        ax.plot([xi, xi], [a, b], color="#c9c9c9", lw=2, zorder=2, solid_capstyle="round")
    for run in (REAL, SD15):
        ax.scatter(x, sup[run], s=42, color=COLOR[run], edgecolor="white", lw=1.2, zorder=3,
                   label=LABEL[run] + (" (CFG 7.5)" if run == SD15 else ""))
    lo, hi = sup[[REAL, SD15]].min().min(), sup[[REAL, SD15]].max().max()
    ax.set_ylim(lo - 0.6, hi + 1.0)
    for xi, gap, top in zip(x, sup["gap"], sup[[REAL, SD15]].max(axis=1)):
        ax.text(xi, top + 0.22, f"{gap:+.1f}", ha="center", va="bottom", fontsize=7, color=INK_2)
    ax.set_xticks(x, [f"{s}\n({n})" for s, n in zip(sup.index, sup["n"])], fontsize=7.4)
    ax.set_ylabel("mean CLIP score")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", frameon=False, fontsize=7.8, ncol=2)
    ax.set_title("Prompt alignment by supercategory (n prompts); number above = SD 1.5 minus real",
                 loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "m3_alignment_supercategory.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_supercategory(sup):
    sup = sup.sort_values("sd21_minus_sd15")
    y = np.arange(len(sup))
    fig, ax = plt.subplots(figsize=(7.6, 3.5))
    ax.axvline(0, color=COLOR[REAL], lw=1.2, ls="--", zorder=1)
    ax.text(0, len(sup) - 0.35, " real COCO", color=INK_2, fontsize=7.5, va="bottom")
    for yi, (_, r) in zip(y, sup.iterrows()):
        ax.plot([r.sd15_gap, r.sd21_gap], [yi, yi], color="#c9c9c9", lw=2, zorder=2,
                solid_capstyle="round")
    ax.scatter(sup["sd15_gap"], y, s=42, color=COLOR[SD15], edgecolor="white", lw=1.2, zorder=3,
               label=LABEL[SD15])
    ax.scatter(sup["sd21_gap"], y, s=42, color=COLOR[SD21], edgecolor="white", lw=1.2, zorder=3,
               label=LABEL[SD21])
    ax.set_yticks(y, [f"{name} ({int(n)})" for name, n in zip(sup.index, sup["n"])])
    ax.set_xlabel("mean CLIP score minus the real images' score for the same captions")
    ax.set_ylim(-0.7, len(sup) - 0.1)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper right", frameon=False, fontsize=7.8, handletextpad=0.3)
    ax.set_title("Prompt alignment by COCO supercategory (n prompts), sorted by SD 2.1 minus SD 1.5",
                 loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "m3_model_supercategory.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_side_by_side(p, df):
    from evaluate import clip_score

    picks = side_prompts(p)
    real_clip = df.set_index("prompt_id")[REAL]
    sd21_clip = df.set_index("prompt_id")[SD21]
    cols = [("Real COCO", REAL), ("SD 1.5", SD15_LOCAL), ("SD 2.1 base", SD21)]
    half = (len(picks) + 1) // 2
    thumb = 1.22
    # 3 image columns, a narrow spacer, 3 more image columns
    fig, grid = plt.subplots(half, 7, figsize=(6 * thumb + 0.45, half * (thumb + 0.62)),
                             gridspec_kw={"wspace": 0.04, "hspace": 0.62,
                                          "width_ratios": [1, 1, 1, 0.22, 1, 1, 1]})
    for ax in grid[:, 3]:
        ax.axis("off")
    axes = np.concatenate([grid[:, :3], grid[:, 4:]], axis=1)
    for k, r in enumerate(picks.itertuples()):
        row, block = k % half, k // half
        for j, (title, run) in enumerate(cols):
            ax = axes[row, block * 3 + j]
            if run == REAL:
                path, score = ROOT / r.real_image_path, real_clip[r.prompt_id]
            else:
                path = OUT / run / f"{r.prompt_id}.png"
                if not path.is_file():
                    raise FileNotFoundError(f"{path} missing; see the usage notes at the top")
                with Image.open(path) as im:
                    score = sd21_clip[r.prompt_id] if run == SD21 else clip_score(im, r.prompt)
            with Image.open(path) as im:
                ax.imshow(im.convert("RGB").resize((256, 256), Image.BICUBIC))
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_xlabel(f"{score:.1f}", fontsize=6.8, labelpad=1.5, color=INK_2)
            if row == 0:
                ax.set_title(title, fontsize=8.2, fontweight="bold", y=1.36, color=INK)
        caption = "\n".join(textwrap.wrap(f"{r.supercategory}: {r.prompt}", 58, max_lines=2,
                                           placeholder=" ..."))
        lead = axes[row, block * 3]
        lead.text(0, 1.04, caption, transform=lead.transAxes, fontsize=6.4, color=INK, ha="left",
                  va="bottom", clip_on=False, linespacing=1.15)
    fig.savefig(FIG / "m3_model_side_by_side.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--write-prompts", action="store_true",
                    help="only write the side-by-side prompt list for run_model.py")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    p = prompts()

    picks = side_prompts(p)
    picks[["prompt_id", "image_id", "prompt", "category", "supercategory", "real_image_path"]].to_csv(
        SIDE_PROMPTS, index=False)
    if args.write_prompts:
        print(f"wrote {SIDE_PROMPTS.relative_to(ROOT)} ({len(picks)} prompts)")
        return

    fig_tradeoff()
    fig_alignment(p)
    if not (OUT / "fid_scores" / f"{SD21}.csv").is_file():
        print(f"{SD21} not scored yet: wrote only the trade-off and alignment figures")
        return

    sc = scores()
    df = paired(p)
    sup = by_group(df, "supercategory")
    cat = by_group(df, "category")
    sup.round(3).to_csv(TABLES / "model_clip_by_supercategory.csv")
    cat.round(3).to_csv(TABLES / "model_clip_by_category.csv")

    sm, pr = summary(sc, df)
    for k, v in pr.items():
        sm[k] = [np.nan, np.nan, v]
    sm.round(3).to_csv(FIG / "m3_model_summary.csv", index=False)
    print(sm.round(2).to_string(index=False))
    print(sup.round(2).to_string())

    fig_metrics(sm)
    fig_supercategory(sup)
    fig_side_by_side(p, df)
    print(f"wrote figures to {FIG.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
