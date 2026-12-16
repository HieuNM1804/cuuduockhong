# CLIP ViT-B/32 distillation on Sketchy-Ext-2

The joint target is 82 mAP@200 and 80 P@200 from one student. The experiments use all 21 unseen classes to tune hyperparameters and select checkpoints. Scores are exploratory and test-selected. No unseen labels enter the training loss. A final claim of generalization needs independent evaluation.

## Distillation with a second sketch view

The strongest joint score to date is **81.049 mAP@200 and 78.965 P@200** on the same `mirror2` checkpoint. `shift2` has higher mAP but lower P. These are raw-image replay scores on Colab from `results/kd_pair32_replay.json`. All 30 unit tests passed in that run.

| Student extra view | Target | Epoch | mAP@200 | P@200 | Zero hits |
|---|---|---:|---:|---:|---:|
| Mirrored sketch | Clean sketch teacher | 2 | 81.049 | 78.965 | 164 |
| Integer shift over one patch | Clean sketch teacher | 2 | 81.124 | 78.941 | 165 |
| Integer shift over one patch | Shared alternatives | 2 | 80.568 | 78.439 | 171 |

Only the student sketch branch sees an additional view during training. We match its affinities over the 104 seen text descriptions to the cached teacher distribution of the unmodified sketch. The extra term has coefficient .5 inside the modality loss. The clean pair still drives the original domain loss. This tests invariance to orientation or displacement with no inference changes. Additional ablations are needed to isolate augmentation from the effect of increasing the sketch loss weight.

`results/paired_pool.json` reports paired fast precision diagnostics. For `pool3`, disabling the sketch prompts reduces P from 78.65 to 55.48. Disabling the photo prompts gives 75.45. Both branches frozen give 33.84. The teacher has P at least .8 on 615 queries where `pool3` scores below .2. The largest teacher advantages by class occur on saw (+26.43), seagull (+25.12) and door (+24.87). The mirrored view still leaves more queries with zero hits than `pool3`.

## Raw-image replay on Colab A100

| Setting | LR | Epoch | mAP@200 | P@200 |
|---|---:|---:|---:|---:|
| Original loss, constant LR | .10 | 2 | 80.307 | 78.175 |
| Original loss, decay after epoch 3 | .10 | 2 | 80.307 | 78.175 |
| Alternatives from the same view | .10 | 2 | 80.038 | 77.883 |
| Semantic residual | .10 | 2 | 80.580 | 78.476 |
| Semantic residual with changed weights and temperatures | .075 | 2 | 80.161 | 78.255 |
| Original loss, decay after epoch 3 | .05 | 2 | 80.382 | 78.364 |
| Shared alternative classes (`pool3`) | .05 | 3 | 80.756 | 78.649 |

`results/replay32.json` records the original evaluator scores as `repo_map` and `repo_p`, prompt digests and fast top-200 diagnostics. All rows use one seed (42) and three prompt tokens per layer. The five-epoch controls differ from the manuscript result of 81.1 / 79.1. We have not isolated why. The matched .05 comparison gains 0.374 mAP and 0.286 P. This experiment alone cannot establish novelty or significance.

## Where pooling fails

Fast top-200 precision rises on 11 of 21 classes relative to `alt2`. The largest gains are rhinoceros (+8.31 points), skyscraper (+8.28) and mouse (+5.87). Seagull loses 6.89 points, door loses 6.46 and wheelchair loses 5.54. The count of queries with zero hits rises from 131 to 155. Among the top 200 results for each door sketch, 41,436 slots across all queries contain a window. Saw sketches retrieve swords in 30,455 slots. Aggregate gains can conceal worse results on ambiguous sketches.

## Reproduction

Open [Sketchy_B32.ipynb](Sketchy_B32.ipynb) in Colab with an A100 80 GB. The default run uses `kd_32view/mirror`. Place the private teacher cache in `MyDrive/KD-SBIR-A100/zs_export.ckpt`. The notebook checks its SHA-256, downloads Sketchy via KaggleHub, saves the revision, configuration and prompt checkpoints to Drive, and re-encodes the selected student from raw images. Local unit test code is in `tests/`. All training and evaluation for this study run on Colab. No dataset, prompt weights or teacher weights are published.

Student training uses SGD with momentum .9, batch 64, weight decay .0001, and independent visual prompts at all 12 layers. The fixed teacher has nine tokens per layer and one pretraining epoch at LR .03. Domain distillation uses the original sketch-to-photo symmetric KL with weight 2 and temperature .07. Test retrieval only requires the prompted image encoder and cosine similarity.

For each configuration we select an end-of-epoch checkpoint by maximizing `min(mAP - 82, P - 80)` in percentage points with mAP as tie-breaker. The `_avg` rows average weights from steps 301 through 899 for diagnostics. `kd_round*` logs are early one-epoch screens at momentum .95. Inspect `configs/` for per-run overrides and the `status` field in each log before using it.

## Modality losses

* `pool` starts from modality-specific image-text distillation. Remove the true class, average the teacher logits over the 103 remaining categories for a sketch and a photo from its class, and match both students to the common distribution. Temperature .035 and relative weight .25. A pair shares a label, with no instance correspondence assumed.
* `sem` subtracts average background affinity to each category before matching residual scores. Opposite-view class means weight the residuals. See `src/semantic.py`.
* `ground` rotates centered text vectors towards the opposite-view class centroids, within each encoder's native feature space. Centroids are computed from the first training epoch using a frozen unprompted student and the cached teacher. The mean text component and class-specific residual length are preserved before normalization.

## Additional raw-image replay

`results/kd_more32_replay.json` contains six checkpoints evaluated on the same gallery. All 25 unit tests passed on Colab in this replay. Each pair below uses the best ordinary epoch of a three-epoch run. All rows use LR .05 except blend and the one-token pair, which use .025.

| Modality objective | Tokens | Checkpoint | mAP@200 | P@200 |
|---|---:|---|---:|---:|
| Text rotated towards visual centroids | 3 | ground2 | 79.929 | 77.883 |
| Rotation plus shared alternatives | 3 | blend2 | 79.894 | 77.730 |
| Original | 1 | one3 | 80.261 | 77.894 |
| Shared alternatives | 1 | onepool2 | 80.463 | 78.213 |
| Text-to-image ranking, excluding label matches | 3 | rank2 | 80.617 | 78.434 |
| Ranking plus shared alternatives | 3 | rankpool2 | 80.651 | 78.467 |

A text concept can rank images even when its own class is absent from a batch. `rank` transfers this ordering by applying symmetric KL over images per text column separately in each modality. It masks all literal matches. The combined objective underperformed `pool3`. Pooling alone also improved over the one-token control (+0.203 mAP, +0.318 P before rounding the table). These are single-seed comparisons.

## Projection, temperature and prompt capacity

`results/kd_tune32_replay.json` contains eight checkpoints re-encoded from raw images. All 28 tests passed in this Colab run. Same LR .05, three epochs, seed 42 and original domain loss. Unless specified, the student has three tokens per layer per branch.

| Modality objective | Checkpoint | mAP@200 | P@200 |
|---|---|---:|---:|
| Transfer orthogonal to text contrasts | span2 | 79.737 | 77.655 |
| Transfer full projected features | full2 | 80.314 | 78.325 |
| Orthogonal transfer plus pooling | spanpool2 | 79.628 | 77.640 |
| Original with nine tokens | nine2 | 80.632 | 78.345 |
| Pooling with nine tokens | ninepool2 | 79.825 | 77.568 |
| Pooling with teacher sketch T=.014 | sharpteach3 | 80.417 | 78.322 |
| Pooling with teacher sketch T=.028 | softteach2 | 80.435 | 78.325 |
| Pooling with modality weight 1 | lowercm2 | 80.326 | 78.217 |

`src/transport.py` uses an orthogonal Procrustes fit on epoch-one training views from both branches. It aligns frozen teacher representations with unprompted student coordinates. Requiring agreement in the complement of the text span performed worse than transferring all projected features. Increasing the number of tokens reversed the gain from pooling. The three-token setting remains the strongest of the matched pooling variants.
