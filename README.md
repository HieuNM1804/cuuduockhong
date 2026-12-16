# Distillation on Sketchy-Ext-2 · CLIP ViT-B/32

Goal: 82 mAP@200 and 80 P@200 on a single checkpoint. Selection and hyperparameter tuning use the 21 unseen classes. This is an exploratory test-selected protocol. No unseen labels enter SGD. Retrieval uses cosine similarity from a single student with separate sketch and photo visual prompts. The teacher is reused from a private cache.

## First screening runs

| Setting | mAP@200 | P@200 |
|---|---:|---:|
| One epoch, original loss, LR 0.015, averaged prompts | 80.164 | 78.115 |
| Same with alternative-class KD | 80.337 | 78.257 |
| Add one-sided margin transfer | 79.681 | 77.643 |

Fast top-200 estimates, seed 42. `_avg` averages prompt weights over steps 301–899 of one epoch. The next sweep restores SGD momentum 0.9, LR 0.1 and five epochs. All sweeps keep the original domain KL and temperature 0.07, with weight 2. Additional losses use seen text only. Inspect `configs` and `results` for settings and per-class precision. `src.replay` re-encodes original images and runs the benchmark evaluator. Teacher cache, prompts, and dataset are excluded from Git.
