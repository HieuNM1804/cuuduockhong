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

The `paper` control retains the original KD loss. The name denotes the loss, not an exact reproduction. The cached teacher uses nine visual tokens per layer, LR 0.03 and momentum 0.9. These match the manuscript. The five-epoch control uses three student tokens, SGD with LR 0.1, momentum 0.9, batch size 64 and weight decay 0.0001. The first screening runs used different SGD settings. `tail` and `pool` also decay the learning rate after epoch three. Do not attribute changes across schedules solely to the loss. The directory names preserve the original run IDs.


## How we select checkpoints

The main comparison uses individual end-of-epoch checkpoints. For each configuration, rank by the smaller of the two margins to the goals (mAP minus 82, precision minus 80), then by mAP. Both metrics must clear their respective goals on that same checkpoint. The averaged weights are a separate diagnostic. The two controls in `kd_32match` match the LR and decay schedules of `tail` / `sem` and `pool` respectively. The `sem2` setting changes several hyperparameters and is exploratory. Check `status` before using any log. A running log is incomplete.

The five-epoch control reaches 80.30 / 78.17 at epoch 2 in the fast evaluation. The manuscript reports 81.1 / 79.1. We keep these distinct until the discrepancy is resolved. These runs are single-seed and cannot establish significance or novelty.
