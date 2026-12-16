# Distillation on Sketchy-Ext-2 · CLIP ViT-B/32

Goal: 82 mAP@200 and 80 P@200 on a single checkpoint. Selection and hyperparameter tuning use the 21 unseen classes. This is an exploratory test-selected protocol. No unseen labels enter SGD. Retrieval uses cosine similarity from a single student with separate sketch and photo visual prompts. The teacher is reused from a private cache.

## First screening runs

| Setting | mAP@200 | P@200 |
|---|---:|---:|
| One epoch, original loss, LR 0.015, averaged prompts | 80.164 | 78.115 |
| Same with alternative-class KD | 80.337 | 78.257 |
| Add one-sided margin transfer | 79.681 | 77.643 |

Fast top-200 estimates, seed 42. `_avg` averages prompt weights over steps 301–899 of one epoch. The next sweep restores SGD momentum 0.9, LR 0.1 and five epochs. All sweeps keep the original domain KL and temperature 0.07, with weight 2. Additional losses use seen text only. Inspect `configs` and `results` for settings and per-class precision. `src.replay` re-encodes original images and runs the benchmark evaluator. Teacher cache, prompts, and dataset are excluded from Git.

## Semantic residual experiment

`configs/kd_32sem.json` defines an extra training loss over the 103 alternatives to a seen class. Each score subtracts the candidate's background similarity estimated from other categories, excluding the query and candidate classes. The teacher weights these residuals using the opposite modality's category average. The student matches its own teacher view with a centered Huber loss. This keeps mismatched instances from directly supervising one another. `sem_cross=0` removes cross-view weighting and `sem_bg=0` disables background subtraction. Results are pending.

The `paper` control retains the original KD loss. The name denotes the loss, not an exact reproduction. The precomputed teacher has nine visual tokens, a different learning rate, and different momentum from the manuscript. `tail` and `pool` also decay the learning rate after epoch three. Do not attribute changes across schedules solely to the loss. The directory names preserve the original run IDs.
