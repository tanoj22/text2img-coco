# Results: guidance-scale sensitivity (Milestone 3)

Setup: SD 1.5, DDIM, 30 steps, trailing spacing, seed 42, 512 x 512, final-layer CLIP embeddings,
the 500 captions in `data/fid_prompts.csv`. Only the guidance scale changes: CFG in {1, 4, 7.5, 12}.
CFG 7.5 is the shared baseline run. FID compares each run with the 1,500 subset images whose
captions are not in the prompt set. CLIP score uses torchmetrics CLIPScore with ViT-B/16.

Figures (copies of the notebook output in `outputs/figures/`):
- `report/figures/m3_cfg_fid_vs_clip.png`: FID vs CLIP trade-off across guidance scales
- `report/figures/m3_cfg_metrics.png`: FID, IS and CLIP against CFG
- `report/figures/m3_cfg_examples.png`: the same prompts at CFG 1, 4 and 12

Numbers: `outputs/tables/sensitivity_cfg.csv`.

| CFG | FID (lower is better) | IS | CLIP | Mean time (s/image) |
|----:|----:|----:|----:|----:|
| 1   | 160.84 | 9.59 ± 1.03 | 25.92 | 1.81 |
| 4   | 94.12  | 17.50 ± 2.56 | 30.88 | 2.47 |
| 7.5 | 93.19  | 17.10 ± 2.04 | 31.29 | n/a |
| 12  | 93.43  | 17.43 ± 1.37 | 31.39 | 2.47 |
| real COCO | 79.08 | 16.49 ± 1.85 | 30.75 | |

## Findings

1. **Guidance is necessary.** Without guidance (CFG 1), FID is 160.8, about twice the real-image
   floor of 79.1. IS falls to 9.6 and CLIP to 25.9. The images are washed-out, cluttered scenes
   that often lose the subject. In the "woman smiling above bananas" prompt, for example, the
   woman is missing and a crowd fills the frame.

2. **Almost all of the gain comes between CFG 1 and 4.** FID drops by 67 points, IS nearly doubles
   and CLIP rises 5.0 points. 90% of the 500 prompts score higher at CFG 4 than at CFG 1.

3. **Above CFG 4, realism plateaus but alignment keeps improving slowly.** FID stays within about
   one point across 4, 7.5 and 12 (94.1, 93.2, 93.4). At N = 500, a gap that size is too small to
   separate the three settings. CLIP keeps rising: +0.41 from 4 to 7.5 (paired standard error
   0.10, better on 57% of prompts), then only +0.11 from 7.5 to 12 (standard error 0.08, so not
   significant). CFG 4 already matches real images on CLIP (30.88 vs 30.75). 7.5 and 12 exceed
   them, which says the images match the text closely, not that they look more real.

4. **No FID penalty at CFG 12 at this sample size, but diversity starts to drop.** We expected
   FID to rise at high guidance. It did not: 12 scores the same as 7.5. The visible change is
   in the IS spread, which falls from 2.56 (CFG 4) and 2.04 (CFG 7.5) to 1.37 (CFG 12), meaning
   the images vary less from split to split. The example grid shows the usual high-guidance
   style: larger subjects, stronger saturation and contrast, cleaner but more "stock photo"
   scenes. With 500 images, FID is too noisy and too biased to pick up this shift.

5. **The trade-off is mild in this range.** On the FID vs CLIP plot, the runs drop steeply from
   CFG 1 to 4, then form a flat cluster from 4 to 12, all about 14 FID points above the real
   images. Between 4 and 12, guidance buys a little alignment at no measurable cost in FID.
   **CFG 7.5 is a reasonable default:** it is within noise of the best FID, and most of the
   CLIP gain is already in place by 7.5. Going to 12 adds almost no alignment and reduces
   diversity.

6. **Cost.** CFG 1 is about 27% faster (1.81 s vs 2.47 s per image on an RTX 3090). diffusers
   skips the unconditional pass when guidance is 1 or less. Above 1, cost does not depend on the
   scale. The CFG 7.5 baseline ran on a different machine, so its time is not comparable.

## Caveats

- One seed and N = 500. FID at this size is biased upward (the real-image floor is 79, not about
  0) and has no error bar here. Differences of about 1 FID point between CFG 4, 7.5 and 12
  should be read as ties.
- CFG 1, 4 and 12 were generated and scored on an RTX 3090. The baseline (7.5) ran on another
  CUDA machine. To check scoring matches, we re-scored the real images on the 3090: FID 79.10,
  IS 16.49, CLIP 30.76, against the shared 79.08 / 16.49 / 30.75. Generation can still differ
  slightly between GPUs at the same seed.
- These results agree with Milestone 2 (10 prompts, CLIP only): most of the gain from 1 to 4,
  and a small CLIP rise above that. FID now shows that realism does not keep improving past
  CFG 4.
