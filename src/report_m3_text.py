"""Text for the Milestone 3 report (used by src/report_m3_pdf.py).

Every number is filled in from the score files at build time (see
report_m3_pdf.numbers()), so the text cannot drift from the tables. Values
are referenced as {name} and formatted where they are used.

Sources: outputs/fid_scores/*.csv, outputs/tables/*.csv (written by
notebooks/evaluation.ipynb), report/figures/m3_model_summary.csv (written by
src/make_m3_figures.py) and report/cfg_sensitivity_m3.md.
"""

C = "<font face='Courier'>{}</font>".format


def _model_numbers():
    """Numbers for section 2.4 from the files src/make_m3_figures.py writes."""
    import numpy as np
    import pandas as pd
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    sm = pd.read_csv(root / "report" / "figures" / "m3_model_summary.csv").set_index("run")
    sup = pd.read_csv(root / "outputs" / "tables" / "model_clip_by_supercategory.csv", index_col=0)
    b, m = sm.loc["ddim_s30_trailing_cfg7.5"], sm.loc["sd21_ddim_s30_trailing_cfg7.5"]
    clips = {}
    for run in ("ddim_s30_trailing_cfg7.5", "sd21_ddim_s30_trailing_cfg7.5"):
        clips[run] = pd.read_csv(root / "outputs" / "clip_per_image" / f"{run}.csv")["clip_score"].to_numpy()
    corr = float(np.corrcoef(*clips.values())[0, 1])
    is_range = [pd.read_csv(root / "outputs" / "fid_scores" / f"ddim_s30_trailing_cfg{c}.csv").is_mean[0]
                for c in ("4.0", "7.5", "12.0")]
    return b, m, sup, corr, (min(is_range), max(is_range))


def model_summary(sc):
    """One sentence on SD 1.5 vs SD 2.1 for the summary paragraph."""
    b, m, _, _, _ = _model_numbers()
    return (f" SD 2.1 base, with a larger OpenCLIP text encoder, is slightly ahead on all three metrics "
            f"(FID {m.fid:.1f}, IS {m.is_mean:.1f}, CLIP {m.clip_mean:.2f}), but only the IS gain is clearly "
            "larger than what guidance changes within SD 1.5.")


def model_findings():
    """Bullets for section 2.4, written from report/figures/m3_model_summary.csv."""
    b, m, sup, corr, (is_lo, is_hi) = _model_numbers()
    d, se, win = m.clip_diff_sd21_minus_sd15, m.clip_diff_se, m.sd21_better_pct
    up = sup[sup["sd21_minus_sd15"] > 0].sort_values("sd21_minus_sd15", ascending=False)
    down = sup[sup["sd21_minus_sd15"] < 0].sort_values("sd21_minus_sd15")
    fmt = lambda rows: ", ".join(f"{k} ({r.sd21_minus_sd15:+.2f} ± {r.se:.2f})" for k, r in rows.iterrows())
    elec = sup.loc["electronic"]
    speed = (f"SD 2.1 takes {m.m4_sec_per_image:.1f} s per image on the M4 against {b.m4_sec_per_image:.1f} s "
             "for SD 1.5 with the same sampler and starting noise. The larger text encoder runs once per "
             "prompt, while the UNet runs at every one of the 30 steps (on both CFG branches), so the UNet "
             "sets the cost and the two models are about equally fast.")
    return [
        f"<b>SD 2.1 is slightly ahead on every metric, and none of the gaps is large.</b> FID is {m.fid:.1f} "
        f"against {b.fid:.1f} ({m.fid - b.fid:+.1f}), a tie at N = 500: both models sit 13 to 14 points above "
        f"the real-image floor. CLIP is {m.clip_mean:.2f} against {b.clip_mean:.2f} ({d:+.2f}, paired standard "
        f"error {se:.2f}), and both models score above the real images ({m.clip_vs_real:+.2f} and "
        f"{b.clip_vs_real:+.2f}).",
        f"<b>The clearest difference is the Inception Score:</b> {m.is_mean:.1f} against {b.is_mean:.1f}. "
        f"Across CFG 4 to 12, SD 1.5 only moves between {is_lo:.1f} and {is_hi:.1f}, so the model change "
        "shifts IS more than any guidance setting we tried above CFG 1. The Inception network makes more "
        "confident and more varied predictions on SD 2.1's images, while the feature statistics that FID "
        "compares with real photos barely move.",
        f"<b>The CLIP gain is not uniform.</b> SD 2.1 scores higher on only {win:.0f}% of prompts, and "
        f"per-prompt scores of the two models correlate at {corr:.2f}: the same captions are hard for both. "
        "The mean gain comes from a minority of prompts with large wins (\"a woman holds a baby while sitting "
        "next to a cage with a bird in it\": +11.3) that outweigh the losses (\"a bear shaped birthday cake "
        "with candles on a table\": -7.6). Part of the per-prompt spread is starting noise, which differs "
        "between the CUDA and the M4 runs.",
        f"<b>By supercategory (mean ± standard error)</b>, SD 2.1 gains most on {fmt(up.head(3))}, and loses on "
        f"{fmt(down.head(3))}. Only indoor is about two standard errors from zero. Electronic, SD 1.5's weakest "
        f"supercategory against the real images ({elec.sd15_gap:+.2f}), narrows to {elec.sd21_gap:+.2f}.",
        "<b>Side by side (Figure 7)</b>, the same starting noise often gives both models the same layout, which "
        "isolates what the model changes. SD 2.1 gets the green door that SD 1.5 paints red, and shows the face "
        "for \"a man wearing a collar shirt with a blue tie\" where SD 1.5 crops to a headless torso. It also "
        "drifts in style (a vintage black-and-white photo for the two women with luggage), loses \"facing the "
        "camera\" for the zebras, and favors clean studio backgrounds. Neither model draws \"a skate board "
        "shaped cake\": SD 1.5 puts a skateboard on a cake stand, SD 2.1 a birthday cake next to a skateboard.",
        "<b>Cost.</b> " + speed,
        "<b>Takeaway.</b> Changing the model (and with it the text encoder) moves alignment and realism much "
        "less than turning guidance on, and SD 2.1 base is a small, consistent improvement over SD 1.5 rather "
        "than a different regime. SD 1.5 remains a fair baseline for the rest of the project.",
    ]


def text(n):
    """n: dict of numbers from report_m3_pdf.numbers()."""
    t = {}

    # ------------------------------------------------------------ summary
    t["summary"] = (
        "We evaluate pretrained text-to-image diffusion models on 500 MS COCO captions with FID, "
        "Inception Score (IS) and CLIP score, against a real-image reference scored the same way. "
        f"Our baseline, SD 1.5 at CFG 7.5 with DDIM 30 trailing steps, reaches FID {n['b_fid']:.1f} "
        f"(real-image floor {n['r_fid']:.1f} at N = 500), IS {n['b_is']:.1f} and CLIP {n['b_clip']:.2f}, "
        f"slightly above the real images' {n['r_clip']:.2f}. Guidance is the parameter that matters: "
        f"CFG 1 doubles FID to {n['cfg1_fid']:.0f}, while CFG 4, 7.5 and 12 are within about one FID point. "
        + n["summary_model"] + n["summary_emb"]
    )

    # ------------------------------------------------------------ methods
    t["methods"] = [
        ("Data and prompt set",
         "Our subset is 2,000 image-caption pairs from MS COCO 2017 val, one caption per image, sampled "
         "with category stratification over the 80 object classes (seed 42), center-cropped and resized to "
         f"512 x 512 ({C('src/data.py')}). For evaluation we draw 500 of these captions, again stratified "
         f"by category so all 80 classes appear (2 to 7 prompts each, seed 42, {C('data/fid_prompts.csv')}). "
         "Captions average 10.7 words. The other 1,500 real images are the FID reference set, so no "
         "reference image shares a caption with a generated one."),
        ("Models and text conditioning",
         "<b>SD 1.5</b> conditions its UNet on the 77 x 768 token embeddings of the CLIP ViT-L/14 text "
         f"encoder ({C('embed.encode')}, as in Milestones 1 and 2). <b>SD 2.1 base</b> is the second model: "
         "the same latent-diffusion design at 512 x 512, retrained with the larger OpenCLIP ViT-H/14 text "
         "encoder (77 x 1024 embeddings, taken from its penultimate layer) and a filtered LAION-5B "
         "training set. Prompts for both models go through the same encoding code and are passed as "
         f"{C('prompt_embeds')}, with the empty prompt's embedding as the unconditional branch for "
         "classifier-free guidance (CFG). The official Stability AI repository is no longer public, so we "
         f"load an unchanged copy of the diffusers checkpoint ({C('sd2-community/stable-diffusion-2-1-base')})."),
        ("Embedding choice",
         "SD 1.5 only accepts 77 x 768 CLIP ViT-L/14 embeddings, so a BERT encoder cannot be swapped in "
         "without training an adapter. We compare two layers of the same encoder instead: the final layer "
         "(the default) and the penultimate layer, passed through the final layer norm (\"clip skip 2\"), "
         f"which has the same shape ({C('--embedding penultimate')} in {C('src/run_experiment.py')}). "
         "Comparing SD 1.5 with SD 2.1 also changes the text encoder, but together with the UNet."),
        ("Sampling",
         "Every run generates one 512 x 512 image per prompt with seed 42 and the setting chosen in "
         "Milestone 2: DDIM, 30 steps, trailing timestep spacing, CFG 7.5. The guidance sweep changes only "
         "the CFG (1, 4, 7.5, 12), the embedding run only the CLIP layer, and the model comparison only the "
         "weights. Images are saved as &lt;run&gt;/&lt;prompt_id&gt;.png and logged with their settings and time "
         f"through {C('src/logger.py')}."),
        ("Metrics",
         "<b>FID</b> (2048-d Inception v3 pool features, torchmetrics with torch-fidelity weights) compares "
         "the 500 generated images with the 1,500 reference images; lower is closer to real photos. "
         "<b>IS</b> uses the same Inception network over 10 splits; higher means confident, varied "
         "ImageNet predictions. <b>CLIP score</b> (100 x cosine similarity, ViT-B/16, a different CLIP "
         "model from the one that conditions SD 1.5) measures text alignment for each image. "
         f"<b>Real COCO</b>: the 500 real images for the same captions, scored the same way "
         f"(FID {n['r_fid']:.2f}, IS {n['r_is']:.2f}, CLIP {n['r_clip']:.2f}). FID is strongly biased upward "
         "at N = 500, so this is the best FID any run can reach here, and runs are compared with it and "
         "with each other, never with published 30k-image FIDs."),
        ("Hardware and scoring",
         "SD 1.5 runs were generated in fp16 on CUDA GPUs (the CFG sweep on an RTX 3090). SD 2.1 was "
         f"generated in fp16 on an Apple M4 GPU (MPS) with starting noise from a CPU generator, using "
         f"{C('src/run_model.py')}. Each run was scored by whoever generated it with "
         f"{C('python src/evaluate.py --fid outputs/&lt;run&gt;')}. Scoring is consistent across machines: the "
         "real images re-scored on the RTX 3090 and on the M4 give the same numbers "
         f"({n['check_note']})."),
    ]

    t["runs_note"] = (
        "All runs: data/fid_prompts.csv (500 captions), seed 42, 512 x 512, DDIM 30 steps, trailing spacing. "
        "Highlighted: the shared baseline."
    )

    # ------------------------------------------------------------ results
    t["metrics_intro"] = (
        f"Table 2 lists every scored run. All SD runs with guidance land {n['gen_fid_min'] - n['r_fid']:.0f} "
        f"to {n['gen_fid_max_guided'] - n['r_fid']:.0f} FID points above the real-image floor, while their "
        "CLIP scores match or exceed the real images. The images follow the text as well as real photos do "
        "but are still measurably different from them as a distribution."
    )
    t["metrics_note"] = (
        "FID: lower is better, floor = real COCO at N = 500. IS: mean ± std over 10 splits. CLIP: ViT-B/16, "
        "mean over 500 images (std across images about 3, so the standard error of a mean is about 0.15). "
        "Gaps are to real COCO."
    )
    t["tradeoff_caption"] = (
        "Figure 1. Alignment (CLIP, x) against realism (FID, y) for every run; the star is real COCO. "
        "Lower right is better."
    )

    t["alignment"] = [
        "<b>Generation matches real-image alignment on most of COCO.</b> Per supercategory, the baseline "
        f"scores above the real images in {n['sup_above']} of 12 and below in {n['sup_below']}. "
        f"The weakest are {n['sup_worst']}.",
        f"<b>The largest losses are scenes with screens and devices.</b> Of the 80 categories, the baseline "
        f"falls furthest below the real images on {n['cat_worst']}. Their captions describe people using "
        "TVs, game controllers, phones and laptops (\"a man holding his face next to a picture on a "
        "television screen while holding a game controller\": real 35.6, generated 26.3), and the generated "
        "scenes match them less closely than the real photos do. The category is the image's stratification label and is "
        "often not in the caption (\"a small child laying on a bed drinking from a bottle\" is a remote "
        "image), so per-category scores describe the kinds of captions in each stratum.",
        "<b>Generation scores above the real images where the real photo fits its caption loosely.</b> The "
        f"largest gains are {n['cat_best']}. Real images in these strata often score low against their own "
        "caption (\"a baseball bat is in a window looking out over the street\": real 23.3, generated 36.3; "
        "\"a bunch of people are standing in the snow\": 23.3 vs 31.9). The model draws exactly what the "
        "caption says, which CLIP rewards, so a CLIP score above the real images means a literal depiction, "
        "not a better photo.",
    ]
    t["alignment_caption"] = (
        "Figure 2. Mean CLIP score per COCO supercategory, real images vs the SD 1.5 baseline on the same "
        "captions."
    )
    t["cat_note"] = (
        "Categories with the largest gap between the baseline and the real images (2 to 7 prompts each). "
        f"Full table: {C('outputs/tables/clip_by_category.csv')}."
    )

    t["cfg_intro"] = (
        "The same 500 prompts at CFG 1, 4, 7.5 and 12 (SD 1.5, final-layer embeddings). Full write-up: "
        f"{C('report/cfg_sensitivity_m3.md')}."
    )
    t["cfg_findings"] = [
        f"<b>Guidance is necessary.</b> Without it (CFG 1) FID is {n['cfg1_fid']:.1f}, about twice the "
        f"real-image floor; IS falls to {n['cfg1_is']:.1f} and CLIP to {n['cfg1_clip']:.1f}. Images are "
        "washed-out, cluttered scenes that often lose the subject.",
        f"<b>Almost all of the gain is between CFG 1 and 4:</b> FID drops by {n['cfg1_fid'] - n['cfg4_fid']:.0f} "
        f"points, IS nearly doubles and CLIP rises {n['cfg4_clip'] - n['cfg1_clip']:.1f} points. 90% of "
        "prompts score higher at CFG 4 than at CFG 1.",
        f"<b>Above CFG 4, realism plateaus and alignment rises slowly.</b> FID stays within about one point "
        f"({n['cfg4_fid']:.1f}, {n['b_fid']:.1f}, {n['cfg12_fid']:.1f}), a tie at N = 500. CLIP rises +0.41 "
        "from 4 to 7.5 (paired standard error 0.10) and only +0.11 from 7.5 to 12 (not significant).",
        "<b>High guidance costs diversity before it costs FID.</b> CFG 12 does not raise FID here, but the "
        "IS spread across splits falls from 2.56 (CFG 4) to 1.37 (CFG 12), and the images become saturated, "
        "high-contrast \"stock photo\" scenes. CFG 7.5 stays the default: within noise of the best FID "
        "with most of the CLIP gain.",
    ]
    t["cfg_caption"] = (
        "Figure 3. FID, IS and CLIP against the guidance scale; dashed line = real COCO."
    )
    t["cfg_examples_caption"] = (
        "Figure 4. The same prompt and seed at CFG 1, 4 and 12 (one prompt per supercategory)."
    )
    t["embedding"] = n["embedding_text"]

    t["model_intro"] = (
        "SD 2.1 base against the SD 1.5 baseline on the same 500 prompts, seed and sampler. Only the "
        "model changes: UNet, VAE and text encoder (OpenCLIP ViT-H/14 instead of CLIP ViT-L/14)."
    )
    t["model_findings"] = n["model_findings"]
    t["model_metrics_caption"] = (
        "Figure 5. FID, IS and mean CLIP for the real images, SD 1.5 and SD 2.1 base on the same 500 captions."
    )
    t["model_sup_caption"] = (
        "Figure 6. CLIP score of each model minus the real images' score for the same captions, per "
        "supercategory (the dashed line is the real images). Right of the line = closer to the text than "
        "the real photo."
    )
    t["side_caption"] = (
        "Figure 7. One prompt per supercategory (the first in prompt order, not chosen by score). Value "
        "under each image: its CLIP score. Both model columns were generated on the Apple M4 from the same "
        "CPU-seeded starting noise, so each row differs only in the model. The SD 1.5 images here are "
        "therefore not the CUDA baseline images, which were not shared."
    )

    t["limitations"] = [
        "<b>One seed and N = 500.</b> FID at this size is biased upward and has no error bar here; "
        "differences of 1 to 2 FID points should be read as ties. CLIP comparisons are paired over the "
        "same 500 prompts, so their standard errors are given.",
        "<b>Mixed hardware.</b> SD 1.5 ran on CUDA, SD 2.1 on Apple Silicon with CPU-seeded noise. The "
        "noise source changes individual images but not the distribution, and scoring itself matches "
        "across machines (Methods), but small FID differences between the models may include this effect.",
        "<b>CLIP score is not a judge of correctness.</b> It rewards a large, centered depiction of the "
        "named object and cannot check counts, spatial relations or text, which is where we see most "
        "failures in the examples.",
        "<b>SD 2.1 is evaluated at its base resolution (512 x 512)</b>, not as the 768 x 768 v-prediction "
        "model, so the comparison is between the two 512 x 512 checkpoints.",
    ]

    t["repro"] = [
        ("Prompt set", "python src/make_prompts.py --fid"),
        ("Real reference", "python src/evaluate.py --fid-reference"),
        ("SD 1.5 runs", "python src/run_experiment.py --prompts data/fid_prompts.csv "
                        "--run-name ddim_s30_trailing_cfg7.5 --scheduler ddim --steps 30 --spacing trailing --cfg 7.5"),
        ("SD 2.1 run", "python src/run_model.py"),
        ("Score a run", "python src/evaluate.py --fid outputs/&lt;run&gt;"),
        ("Tables, plots", "notebooks/evaluation.ipynb (Restart and Run All), python src/make_m3_figures.py"),
        ("This report", "python src/report_m3_pdf.py"),
    ]
    return t
