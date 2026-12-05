"""
Build report/Milestone3_Report.pdf: Methods and Results draft for Milestone 3.

  1  Summary and Methods (data, models, embedding choice, sampling, metrics)
  2  Results: FID / IS / CLIP for every run, alignment vs FID
  3  Results: prompt vs image alignment per supercategory and category
  4  Results: guidance-scale and embedding sensitivity
  5  Results: model comparison, SD 1.5 vs SD 2.1 base
  6  Limitations and reproduction
  7  Side-by-side grid: real | SD 1.5 | SD 2.1 base (Figure 7)

Inputs: outputs/fid_scores/*.csv and outputs/clip_per_image/*.csv (src/evaluate.py),
outputs/tables/clip_by_*.csv (notebooks/evaluation.ipynb), report/figures/m3_cfg_*.png
(CFG sweep) and the other report/figures/m3_* files (src/make_m3_figures.py).

The embedding row and its text fill in once ddim_s30_trailing_cfg7.5_penult is scored;
until then the report marks it as pending. Rebuild after any new score file:
  python src/make_m3_figures.py
  python src/report_m3_pdf.py
"""
import sys
from pathlib import Path

import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.platypus import KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from report_pdf import (ACCENT, INK_2, MARGIN, PAGE_H, PAGE_W, REPO_URL, RULE, S, TEAM, TEXT_W,  # noqa: E402
                        bullets, fig, table)

REPORT = ROOT / "report"
FIG = REPORT / "figures"
OUT = REPORT / "Milestone3_Report.pdf"
SCORES = ROOT / "outputs" / "fid_scores"
TABLES = ROOT / "outputs" / "tables"

REAL = "real_coco"
BASE = "ddim_s30_trailing_cfg7.5"
PENULT = "ddim_s30_trailing_cfg7.5_penult"
SD21 = "sd21_ddim_s30_trailing_cfg7.5"

# Real images re-scored on other machines to check scoring matches (FID, IS, CLIP)
SCORING_CHECKS = {"RTX 3090": (79.10, 16.49, 30.76)}
M4_CHECK = FIG / "m3_scoring_check_m4.csv"


def header_rule(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(ACCENT)
    canvas.setLineWidth(2)
    canvas.line(MARGIN, PAGE_H - 0.38 * inch, PAGE_W - MARGIN, PAGE_H - 0.38 * inch)
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(INK_2)
    canvas.drawString(MARGIN, 0.33 * inch, "Text-to-Image Generation on MS COCO  |  Milestone 3")
    canvas.drawRightString(PAGE_W - MARGIN, 0.33 * inch, f"Page {doc.page}")
    canvas.restoreState()


# ---------------------------------------------------------------- data


def scores():
    df = pd.concat([pd.read_csv(p) for p in sorted(SCORES.glob("*.csv"))], ignore_index=True)
    return df.set_index("run")


def describe(run):
    """Same naming rules as notebooks/evaluation.ipynb."""
    if run == REAL:
        return "Real COCO", "", "", ""
    model = "SD 2.1 base" if run.startswith("sd21") else "SD 1.5"
    encoder = "OpenCLIP ViT-H/14" if run.startswith("sd21") else "CLIP ViT-L/14"
    emb = "penultimate" if "penult" in run else ("penultimate*" if run.startswith("sd21") else "final")
    cfg = run.split("cfg")[1].split("_")[0]
    return model, encoder, emb, cfg


def run_order(sc):
    def key(run):
        model, _, emb, cfg = describe(run)
        return (run != REAL, model, emb.rstrip("*") != "final", float(cfg) if cfg else 0)
    return sorted(sc.index, key=key)


def fmt_cats(df, k, ascending):
    rows = df.sort_values("gap", ascending=ascending).head(k)
    return ", ".join(f"{c} ({g:+.1f})" for c, g in zip(rows.index, rows["gap"]))


def numbers(sc):
    n = {}
    for key, run in (("r", REAL), ("b", BASE)):
        n[f"{key}_fid"], n[f"{key}_is"], n[f"{key}_clip"] = sc.loc[run, ["fid", "is_mean", "clip_mean"]]
    for c in ("1.0", "4.0", "12.0"):
        tag = "cfg" + c.split(".")[0]
        n[f"{tag}_fid"], n[f"{tag}_is"], n[f"{tag}_clip"] = sc.loc[f"ddim_s30_trailing_cfg{c}",
                                                                     ["fid", "is_mean", "clip_mean"]]
    guided = sc.drop(index=[REAL, "ddim_s30_trailing_cfg1.0"])
    n["gen_fid_min"], n["gen_fid_max_guided"] = guided["fid"].min(), guided["fid"].max()

    sup = pd.read_csv(TABLES / "clip_by_supercategory.csv", index_col=0)
    cat = pd.read_csv(TABLES / "clip_by_category.csv", index_col=0)
    n["sup_above"], n["sup_below"] = int((sup["gap"] > 0).sum()), int((sup["gap"] < 0).sum())
    worst = sup[sup["gap"] < 0].sort_values("gap")
    n["sup_worst"] = ", ".join(f"{s} ({g:+.2f})" for s, g in zip(worst.index, worst["gap"]))
    n["cat_worst"] = fmt_cats(cat, 3, True)
    n["cat_best"] = fmt_cats(cat, 3, False)

    checks = dict(SCORING_CHECKS)
    if M4_CHECK.is_file():
        m4 = pd.read_csv(M4_CHECK).iloc[0]
        checks["Apple M4 (CPU)"] = (m4.fid, m4.is_mean, m4.clip_mean)
    n["check_note"] = "; ".join(f"{k}: FID {v[0]:.2f}, IS {v[1]:.2f}, CLIP {v[2]:.2f}" for k, v in checks.items())
    n["check_note"] += f"; shared reference: {n['r_fid']:.2f}, {n['r_is']:.2f}, {n['r_clip']:.2f}"

    n["has_penult"] = PENULT in sc.index
    if n["has_penult"]:
        p = sc.loc[PENULT]
        dfid, dclip = p.fid - n["b_fid"], p.clip_mean - n["b_clip"]
        n["embedding_text"] = (
            f"<b>Embedding layer.</b> With penultimate-layer embeddings (clip skip 2), SD 1.5 at CFG 7.5 "
            f"scores FID {p.fid:.1f} ({dfid:+.1f} vs the final layer), IS {p.is_mean:.1f} and CLIP "
            f"{p.clip_mean:.2f} ({dclip:+.2f}). See Table 4."
        )
        n["summary_emb"] = (f" Switching SD 1.5 to penultimate-layer CLIP embeddings changes FID by "
                            f"{dfid:+.1f} and CLIP by {dclip:+.2f}.")
    else:
        n["embedding_text"] = (
            "<b>Embedding layer.</b> The penultimate-layer (clip skip 2) run of the 500 prompts is "
            f"<b>pending</b>; its row ({C_(PENULT)}) is added to Tables 2 and 4 when its score file "
            "is pushed. SD 2.1 already conditions on the penultimate layer of its own text encoder, "
            "so the model comparison in section 2.4 also covers a change of encoder and layer."
        )
        n["summary_emb"] = " The penultimate-layer embedding run is pending."

    n["has_sd21"] = SD21 in sc.index
    from report_m3_text import model_findings, model_summary
    n["model_findings"] = model_findings() if n["has_sd21"] else ["SD 2.1 run not scored yet."]
    n["summary_model"] = model_summary(sc) if n["has_sd21"] else ""
    return n


def C_(s):
    return f"<font face='Courier'>{s}</font>"


# ---------------------------------------------------------------- tables


def runs_table(sc):
    rows = [["Run", "Model", "Text encoder", "Layer", "CFG", "Generated on"]]
    hl = []
    for run in run_order(sc):
        if run == REAL:
            continue
        model, enc, emb, cfg = describe(run)
        device = "Apple M4 (MPS)" if run.startswith("sd21") else "CUDA GPU"
        rows.append([run, model, enc, emb, cfg, device])
        if run == BASE:
            hl.append(len(rows) - 1)
    if PENULT not in sc.index:
        rows.append([PENULT, "SD 1.5", "CLIP ViT-L/14", "penultimate", "7.5", "pending"])
    w = TEXT_W
    return table(rows, [w * x for x in (0.31, 0.13, 0.18, 0.13, 0.07, 0.18)], highlight=hl,
                 align_right_from=4)


def metrics_table(sc):
    real = sc.loc[REAL]
    rows = [["Run", "Model", "Layer", "CFG", "FID", "vs real", "IS", "CLIP", "vs real"]]
    hl = []
    for run in run_order(sc):
        r = sc.loc[run]
        model, _, emb, cfg = describe(run)
        rows.append([run, model, emb, cfg, f"{r.fid:.2f}",
                     "" if run == REAL else f"{r.fid - real.fid:+.1f}",
                     f"{r.is_mean:.2f} ± {r.is_std:.2f}", f"{r.clip_mean:.2f}",
                     "" if run == REAL else f"{r.clip_mean - real.clip_mean:+.2f}"])
        if run == BASE:
            hl.append(len(rows) - 1)
    w = TEXT_W
    return table(rows, [w * x for x in (0.29, 0.11, 0.11, 0.06, 0.08, 0.08, 0.12, 0.07, 0.08)],
                 highlight=hl, align_right_from=3)


def category_table():
    cat = pd.read_csv(TABLES / "clip_by_category.csv", index_col=0).sort_values("gap")
    rows = [["Lowest vs real", "n", "Real", "Gen", "Gap", "", "Highest vs real", "n", "Real", "Gen", "Gap"]]
    lo, hi = cat.head(6), cat.tail(6)[::-1]
    for (c1, a), (c2, b) in zip(lo.iterrows(), hi.iterrows()):
        rows.append([c1, int(a.n), f"{a.real:.1f}", f"{a.generated:.1f}", f"{a.gap:+.1f}", "",
                     c2, int(b.n), f"{b.real:.1f}", f"{b.generated:.1f}", f"{b.gap:+.1f}"])
    w = TEXT_W * 0.86
    t = table(rows, [w * x for x in (0.15, 0.05, 0.08, 0.08, 0.08, 0.04, 0.17, 0.05, 0.08, 0.08, 0.08)],
              align_right_from=1)
    t.setStyle(TableStyle([("ALIGN", (6, 0), (6, -1), "LEFT")]))
    return t


def cfg_table(sc):
    rows = [["CFG", "FID", "IS", "CLIP"]]
    hl = []
    for c in ("1.0", "4.0", "7.5", "12.0"):
        r = sc.loc[f"ddim_s30_trailing_cfg{c}"]
        rows.append([f"{float(c):g}", f"{r.fid:.2f}", f"{r.is_mean:.2f} ± {r.is_std:.2f}", f"{r.clip_mean:.2f}"])
        if c == "7.5":
            hl.append(len(rows) - 1)
    r = sc.loc[REAL]
    rows.append(["real", f"{r.fid:.2f}", f"{r.is_mean:.2f} ± {r.is_std:.2f}", f"{r.clip_mean:.2f}"])
    w = TEXT_W * 0.36
    return table(rows, [w * x for x in (0.18, 0.24, 0.34, 0.24)], highlight=hl)


def embedding_table(sc):
    rows = [["Layer", "FID", "IS", "CLIP"]]
    for run, name in ((BASE, "final"), (PENULT, "penultimate")):
        if run in sc.index:
            r = sc.loc[run]
            rows.append([name, f"{r.fid:.2f}", f"{r.is_mean:.2f} ± {r.is_std:.2f}", f"{r.clip_mean:.2f}"])
        else:
            rows.append([name, "pending", "", ""])
    w = TEXT_W * 0.36
    return table(rows, [w * x for x in (0.3, 0.2, 0.3, 0.2)])


def model_table():
    sm = pd.read_csv(FIG / "m3_model_summary.csv")
    rows = [["", "FID", "vs real", "IS", "CLIP", "vs real", "s/image (M4)"]]
    for r in sm.itertuples():
        real = r.run == REAL
        rows.append([r.model, f"{r.fid:.2f}", "" if real else f"{r.fid_vs_real:+.1f}",
                     f"{r.is_mean:.2f} ± {r.is_std:.2f}", f"{r.clip_mean:.2f}",
                     "" if real else f"{r.clip_vs_real:+.2f}",
                     "" if pd.isna(r.m4_sec_per_image) else f"{r.m4_sec_per_image:.1f}"])
    w = TEXT_W * 0.74
    return table(rows, [w * x for x in (0.19, 0.11, 0.11, 0.19, 0.11, 0.12, 0.17)])


def fit_fig(path, max_w, max_h, photo=True):
    """Largest size that fits both max_w and max_h, keeping the aspect ratio."""
    from PIL import Image as PILImage
    with PILImage.open(path) as im:
        w, h = im.size
    return fig(path, min(max_w, max_h * w / h), photo=photo)


def kv_table(pairs, mono=True):
    rows = [[Paragraph(f"<b>{k}</b>", S["cell"]), Paragraph(C_(v) if mono else v, S["cell"])] for k, v in pairs]
    t = Table(rows, colWidths=[TEXT_W * 0.17, TEXT_W * 0.83])
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
    return t


# ---------------------------------------------------------------- pages


def h1(s):
    return Paragraph(s, S["title"])


def h2(s):
    return Paragraph(s, S["h"])


def cap(s):
    return Paragraph(s, S["cap"])


def body(s):
    return Paragraph(s, S["body"])


def build():
    from report_m3_text import text

    sc = scores()
    n = numbers(sc)
    t = text(n)

    story = [
        h1("Text-to-Image Generation on MS COCO: Milestone 3"),
        Spacer(1, 2),
        Paragraph(f"<b>Team:</b> {TEAM} &nbsp;|&nbsp; <b>GitHub:</b> "
                  f'<link href="{REPO_URL}" color="#1f5fa8">github.com/tanoj22/text2img-coco</link> '
                  f"&nbsp;|&nbsp; <b>Notebook:</b> {C_('notebooks/evaluation.ipynb')}", S["sub"]),
        Spacer(1, 3),
        h2("Summary"), body(t["summary"]),
        h2("1. Methods"),
    ]
    for title, para in t["methods"]:
        story += [Paragraph(f"<b>{title}.</b> {para}", S["body"]), Spacer(1, 2.5)]
    story += [Spacer(1, 2), cap("<b>Table 1.</b> Runs. " + t["runs_note"] +
                                " *SD 2.1 uses the penultimate layer of its own encoder by design."),
              Spacer(1, 2), runs_table(sc), PageBreak()]

    # 2. quantitative
    story += [h1("2. Results"), h2("2.1 Quantitative metrics: FID and Inception Score"), body(t["metrics_intro"]),
              Spacer(1, 4), cap("<b>Table 2.</b> Every scored run (500 images each)."), Spacer(1, 2),
              metrics_table(sc), Spacer(1, 2), cap(t["metrics_note"]), Spacer(1, 6)]
    story += [KeepTogether([fig(FIG / "m3_fid_vs_clip.png", TEXT_W * 0.6, photo=False),
                            cap(t["tradeoff_caption"])])]

    # 2.2 alignment
    story += [h2("2.2 Qualitative alignment: prompt vs image")]
    story += bullets(t["alignment"])
    story += [Spacer(1, 3), KeepTogether([fig(FIG / "m3_alignment_supercategory.png", TEXT_W * 0.9,
                                              photo=False), cap(t["alignment_caption"])])]
    story += [Spacer(1, 5), KeepTogether([cap("<b>Table 3.</b> " + t["cat_note"]), Spacer(1, 2), category_table()]),
              Spacer(1, 8)]

    # 2.3 sensitivity
    story += [KeepTogether([h2("2.3 Parameter sensitivity: guidance scale"), body(t["cfg_intro"])]), Spacer(1, 4)]
    left = [cap("<b>Table 4a.</b> Guidance scale (SD 1.5, final layer)."), Spacer(1, 2), cfg_table(sc),
            Spacer(1, 6), cap("<b>Table 4b.</b> Embedding layer (SD 1.5, CFG 7.5)."), Spacer(1, 2),
            embedding_table(sc)]
    right = bullets(t["cfg_findings"])
    pair = Table([[left, right]], colWidths=[TEXT_W * 0.38, TEXT_W * 0.62])
    pair.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                              ("RIGHTPADDING", (0, 0), (0, 0), 10), ("RIGHTPADDING", (1, 0), (1, 0), 0)]))
    story += [pair, Spacer(1, 5), fig(FIG / "m3_cfg_metrics.png", TEXT_W, photo=False),
              cap(t["cfg_caption"]),
              PageBreak(), h2("Embedding choice"), body(t["embedding"]), Spacer(1, 6),
              fig(FIG / "m3_cfg_examples.png", TEXT_W * 0.62), cap(t["cfg_examples_caption"]),
              PageBreak()]

    # 2.4 model comparison
    story += [h2("2.4 Model comparison: SD 1.5 vs SD 2.1 base"), body(t["model_intro"]), Spacer(1, 4)]
    if n["has_sd21"]:
        story += [cap("<b>Table 5.</b> Same 500 prompts, seed and sampler. Time: denoising only, both models "
                      "on the Apple M4 (SD 1.5 timed on the 12 grid prompts)."),
                  Spacer(1, 2), model_table(), Spacer(1, 5),
                  fig(FIG / "m3_model_metrics.png", TEXT_W * 0.92, photo=False), cap(t["model_metrics_caption"]),
                  Spacer(1, 6),
                  KeepTogether([fig(FIG / "m3_model_supercategory.png", TEXT_W * 0.8, photo=False),
                                cap(t["model_sup_caption"])]),
                  h2("Findings")]
        story += bullets(t["model_findings"])
    else:
        story += [body("SD 2.1 run not scored yet.")]

    # 3. limitations, reproduction; then the full-page side-by-side grid (Figure 7)
    story += [Spacer(1, 8), h1("3. Limitations")] + bullets(t["limitations"])
    story += [h2("Reproduction"), kv_table(t["repro"])]
    if n["has_sd21"]:
        story += [PageBreak(), fit_fig(FIG / "m3_model_side_by_side.png", TEXT_W, PAGE_H - 1.75 * inch),
                  cap(t["side_caption"])]

    doc = SimpleDocTemplate(str(OUT), pagesize=letter, leftMargin=MARGIN, rightMargin=MARGIN,
                            topMargin=0.5 * inch, bottomMargin=0.5 * inch,
                            title="Text-to-Image Generation on MS COCO: Milestone 3",
                            author=TEAM, subject="Milestone 3 report", creator="", producer="")
    doc.build(story, onFirstPage=header_rule, onLaterPages=header_rule)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    build()
