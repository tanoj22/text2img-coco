# Results: model comparison, SD 1.5 vs SD 2.1 base (Milestone 3)

Setup: the 500 captions in `data/fid_prompts.csv`, seed 42, 512 x 512, DDIM, 30 steps, trailing
spacing, CFG 7.5. Only the model changes. SD 1.5 is the shared baseline (`ddim_s30_trailing_cfg7.5`,
CLIP ViT-L/14 text encoder, CUDA GPU). SD 2.1 base (`sd21_ddim_s30_trailing_cfg7.5`) has a new UNet and
VAE and the OpenCLIP ViT-H/14 text encoder (77 x 1024, penultimate layer). It was generated on an Apple
M4 GPU with `src/run_model.py`, from `sd2-community/stable-diffusion-2-1-base`, an unchanged copy of
the diffusers checkpoint (the Stability AI repository is no longer public).

Scoring is the shared `python src/evaluate.py --fid outputs/<run>`. On the M4, FID runs on the CPU
because MPS has no float64. To check the M4 scores the same way, we re-scored the 500 real images:
FID 79.06, IS 16.48, CLIP 30.75, against the shared 79.08 / 16.49 / 30.75
(`report/figures/m3_scoring_check_m4.csv`).

Figures and tables (`python src/make_m3_figures.py`):
- `report/figures/m3_model_metrics.png`: FID, IS and CLIP for real images, SD 1.5 and SD 2.1
- `report/figures/m3_model_supercategory.png`: CLIP gap to the real images per supercategory
- `report/figures/m3_model_side_by_side.png`: real | SD 1.5 | SD 2.1 for one prompt per supercategory
- `report/figures/m3_fid_vs_clip.png`: FID vs CLIP for every scored run
- `report/figures/m3_model_summary.csv`, `outputs/tables/model_clip_by_supercategory.csv`,
  `outputs/tables/model_clip_by_category.csv`

| Model | FID (lower is better) | IS | CLIP | s / image (M4) |
|---|---:|---:|---:|---:|
| SD 1.5 | 93.19 | 17.10 ± 2.04 | 31.29 | 17.6 |
| SD 2.1 base | 92.13 | 18.43 ± 1.68 | 31.55 | 16.7 |
| real COCO | 79.08 | 16.49 ± 1.85 | 30.75 | |

## Findings

1. **SD 2.1 is slightly ahead on every metric, and none of the gaps is large.** FID 92.1 vs 93.2
   (-1.1) is a tie at N = 500: both models sit 13 to 14 points above the real-image floor. CLIP is
   +0.27 (paired standard error 0.12), and both models score above the real images.

2. **The clearest difference is the Inception Score:** 18.4 vs 17.1. Across CFG 4 to 12, SD 1.5 only
   moves between 17.1 and 17.5, so changing the model shifts IS more than any guidance setting above
   CFG 1. The Inception network makes more confident and more varied predictions on SD 2.1's images,
   while the statistics FID compares with real photos barely move.

3. **The CLIP gain is not uniform.** SD 2.1 scores higher on only 51% of prompts, and per-prompt scores
   of the two models correlate at 0.57: the same captions are hard for both. The mean gain comes from a
   minority of large wins ("a woman holds a baby while sitting next to a cage with a bird in it": +11.3)
   that outweigh the losses ("a bear shaped birthday cake with candles on a table": -7.6). Part of the
   per-prompt spread is starting noise, which differs between the CUDA and the M4 runs.

4. **By supercategory**, SD 2.1 gains most on indoor (+1.15 ± 0.56), furniture (+0.69 ± 0.53) and
   electronic (+0.67 ± 0.44), and loses on person (-0.99 ± 1.18, only 6 prompts), kitchen
   (-0.55 ± 0.36) and appliance (-0.47 ± 0.43). Only indoor is about two standard errors from zero.
   Electronic, SD 1.5's weakest supercategory against the real images (-1.72), narrows to -1.04.

5. **Side by side**, with the same starting noise the two models often give the same layout, which
   isolates what the model changes. SD 2.1 gets the green door that SD 1.5 paints red, and shows the face
   for "a man wearing a collar shirt with a blue tie" where SD 1.5 crops to a headless torso. It also
   drifts in style (a vintage black-and-white photo for the two women with luggage), loses "facing the
   camera" for the zebras, and favors clean studio backgrounds. Neither model draws "a skate board shaped
   cake": SD 1.5 puts a skateboard on a cake stand, SD 2.1 a birthday cake next to a skateboard.

6. **Cost.** 16.7 s per image for SD 2.1 against 17.6 s for SD 1.5, both on the M4 with the same
   sampler. The larger text encoder runs once per prompt, while the UNet runs at every step, so the two
   models are about equally fast.

**Takeaway.** Changing the model, and with it the text encoder, moves alignment and realism much less
than turning guidance on. SD 2.1 base is a small, consistent improvement over SD 1.5, not a different
regime, and SD 1.5 remains a fair baseline.

## Caveats

- One seed and N = 500, so FID differences of 1 to 2 points are ties. CLIP comparisons are paired over
  the same prompts.
- SD 1.5 ran on CUDA and SD 2.1 on Apple Silicon with CPU-seeded noise. That changes individual images,
  not the distribution, and scoring matches across machines, but small FID differences may include it.
- The SD 1.5 column of the side-by-side grid was regenerated on the M4 for those 12 prompts (same
  starting noise as SD 2.1). It is not the CUDA baseline image, which was not shared. SD 1.5 timing
  comes from those 12 images.
- SD 2.1 is compared at 512 x 512 (the base checkpoint), not as the 768 x 768 v-prediction model.
