# CLIP ViT-B/32 distillation on Sketchy-Ext-2

The joint target is 82 mAP@200 and 80 P@200 from one student. The experiments use all 21 unseen classes to tune hyperparameters and select checkpoints. Scores are exploratory and test-selected. No unseen labels enter the training loss. A final claim of generalization needs independent evaluation.

[Verified checkpoint leaderboard](LEADERBOARD.md) lists the raw-image replay scores, configuration files and checkpoint digests. Rebuild it with `python leaderboard.py`.

[G4 experiments and matched controls](RESEARCH_B32.md) now include a study of 32 contrasting shape descriptions. The retained student is `cuesym2`, seed 42, epoch 2, with **81.699 mAP@200 and 79.397 P@200**. The [configuration](configs/kd_32cue.json) uses extra training metadata connecting drawings to source photos. The [replay](results/kd_cuecheck32_replay.json) evaluates the original images. The mean over three seeds is 80.965 / 78.668. The earlier `refroll` control still edges this mean at 81.007 / 78.708. Neither meets the joint target. Use `SBIR_RESIDENT=1` with the Sketchy split 2 training data and cached DFN5B teacher. The two frozen text encoders also build a reusable text cache on the first run.

## G4 replication on December 17, 2026

| Training device | Raw image evaluation | Student | mAP@200 | P@200 |
|---|---|---|---:|---:|
| A100 | A100 | [depthmass2](results/kd_depthcheck32_replay.json) | 81.430 | 79.119 |
| A100 | G4 | [same weights](results/g4_original_a100.json) | 81.431 | 79.113 |
| G4 | G4 | [gdepthmass2](results/kd_gdepthcheck32_replay.json) | 81.205 | 78.967 |
| G4 | G4 | [apstep2](results/kd_prefixcheck32_replay.json) | 81.376 | 79.066 |

The first two rows share the same SHA-256 digest `d1598b50e59e91703584406372eca3645fc2f5f6a7025a7438e95fbfb55b632f`. Replaying those weights changed each metric by less than 0.006 points. Training from scratch on G4 changed the prompt. The G4 run selected epoch 2 over epoch 3 (81.238, 78.951) by joint margin. Seed 42 alone cannot establish a hardware effect.

The G4 AP variant used average precision among the retrieved hits to calibrate target class mass. The LR drop after epoch 2 cannot explain its epoch 2 score. Mixing the full class distribution of relevant prefixes into text targets reached 80.943 and 78.597. The frequency control reached 80.995 and 78.725. See [all epochs](results/kd_32prefix.json). At that stage we kept the original student.

## G4 rerun of the highest training log and matched alternatives

The [earlier training log](results/kd_32direction.json) records 81.489 mAP and 79.185 P for `apmass2`. Its original weights are unavailable for raw-image replay. `repeatap` uses the same configuration, teacher digest, class order and seed 42. The G4 run kept the inputs in GPU memory with 24 loader workers. The raw-image replay matched `apstep2` on both metrics before its first scheduled LR change.

| G4 sketch alternative target at epoch 2 | Student | mAP@200 | P@200 | Zero hits | P below .20 |
|---|---|---:|---:|---:|---:|
| Original AP calibration | repeatap2 | 81.376 | 79.066 | 135 | 1020 |
| Positive photos weighted by precision at their ranks | seenprecision2 | 81.318 | 79.069 | 133 | 1017 |
| Uniform positive photos | seenuniform2 | 81.237 | 78.960 | 132 | 1019 |
| Positive photos weighted by one minus precision | seenboundary2 | 81.300 | 79.069 | 140 | 1012 |

All 69 tests passed. The [G4 replay](results/kd_witnesscheck32_replay.json) uses the original evaluator for both headline metrics. The two counts come from a separate dense top-200 diagnostic over 12,694 queries. Precision weighting gained only 0.004 P and lost 0.058 mAP against `repeatap2`. Boundary weighting reduced low-precision queries by eight while adding five complete misses. Mouse sketches still retrieved 10,009 raccoon images among their combined top-200 lists under `seenprecision2`. Seagull sketches retrieved 15,317 songbird images. These are repeated retrievals across queries. See [all epochs](results/kd_32witness.json). This comparison supplies no clear evidence of a benefit from reweighting the positive photos.

## Original-image study

The earlier A100 study reached **81.430 mAP@200 and 79.119 P@200** from `depthmass2` on the same checkpoint. See `results/kd_depthcheck32_replay.json`. The gaps at that stage were 0.570 and 0.881 points.

For each training sketch the teacher ranks seen training photos. We move its true-class text probability one quarter of the way toward its precision at 200. Relative odds among the other 103 classes stay fixed. Two independent prompts per block and the shared alternatives loss match `twopool2`. The student uses only visual embeddings during retrieval. The domain objective remains unchanged.

Relative to `twopool2`, the change is +0.039 mAP and +0.149 P. Diagnostic precision rose in 13 of 21 classes including cow (+3.02) and window (+2.73), and fell on rhinoceros (-3.81) and seagull (-2.42). Queries below .20 precision fell from 1,038 to 1,029. Zero-hit queries rose from 138 to 142. Selection on the unseen classes and one seed make these exploratory differences.

`ident` uses the shared alternatives loss below and an extra .5 coefficient on sketch text KD, evaluated on the identical input. Its historical implementation repeats the forward pass. The objective is mathematically equivalent to a 1.5 sketch coefficient. We test the one-pass form separately because floating point differences can affect training. No gain from this control alone is evidence of a novel method. Experiments with transformed images are excluded. Their logs remain for transparency under `results/` and can be reproduced at commit `1c111af`.

Among 22 completed configurations with at least three epochs through `ident`, 18 peaked at epoch 2 and four at epoch 3. Seven had observations after their first decline and none set another record. We use a three-epoch cap for screening and enable `early_stop` to stop at the first decline in the joint criterion in new configurations. Each score is test-selected.

## Retrieval-conditioned text targets

The 31 tests in this Colab run passed. The original evaluator replayed five checkpoints from raw images. See `results/kd_routes32_replay.json`. All runs below use LR .05, three tokens, and coefficient 1.5 for the sketch text objective. The domain loss is unchanged.

| Setting | Selected | mAP@200 | P@200 | Zero hits |
|---|---|---:|---:|---:|
| Higher sketch coefficient | weight3 | 80.387 | 78.300 | 133 |
| Shared alternatives, single forward | once3 | 80.920 | 78.620 | 176 |
| Shared alternatives, repeated original sketch | ident3 | 81.302 | 79.040 | 152 |
| Retrieval-conditioned targets, T=.07 | route2 | 80.395 | 78.320 | 175 |
| Retrieval-conditioned targets, T=.035 | local2 | 80.103 | 78.118 | 158 |

Conditioning on incorrect image classes in the batch hurt the score. The single-pass shared target improves over `weight3` but increases zero-hit queries. Repeating the same input changes the result despite equivalent loss weights, so improvements of this scale need replication.

## When text and retrieval disagree

`src/compat.py` computes the tangent gradient of the original cross-domain loss for each image and projects it onto the text directions. A detached scalar tilt adjusts the text logits when the two gradients disagree. The directional derivative is monotone in this scalar. Its slope, up to scale, is the sum of the student and tilted teacher variances along this direction. Bisection is bounded, so extreme saturated rows can remain in conflict. This analysis is local to the feature gradient of the main text term. It provides no guarantee for the shared prompt update or auxiliary terms.

All 34 Colab tests passed, including comparisons with autograd. Raw-image replay is recorded in `results/kd_aligncheck32_replay.json`.

| Adjustment | Checkpoint | mAP@200 | P@200 | Zero hits |
|---|---|---:|---:|---:|
| Both modalities | align3 | 80.274 | 78.246 | 127 |
| Both with pooling | alignpool3 | 80.875 | 78.538 | 163 |
| Only sketch with pooling | alignsk3 | 80.926 | 78.710 | 152 |

Compared with `once3`, `alignsk3` improves 12 of 21 class precision scores and reduces zero-hit queries from 176 to 152. The largest gains are saw (+2.47) and seagull (+1.81). The largest drops are pear (-1.59), songbird (-1.16) and scissors (-1.15). The aggregate gain is small (+0.006 mAP and +0.090 P).

## Gallery evidence for text distillation

The teacher ranks each of the 104 seen classes by mean sketch-to-photo cosine similarity over its training photos. We calibrate these scores to the teacher text logits using the mean and standard deviation over incorrect classes. The target interpolates both sets of logits. The fixed-mass variant shifts the incorrect logits to keep the teacher probability of the correct class unchanged. The gallery and the teacher are absent at inference.

All 36 Colab tests passed. See `results/kd_gallerycheck32_replay.json` for raw-image replay.

| Gallery contribution | Best checkpoint | mAP@200 | P@200 | Zero hits |
|---|---|---:|---:|---:|
| 50%, fixed mass | gallery2 | 80.238 | 78.184 | 144 |
| 100%, fixed mass | preserve3 | 80.410 | 78.269 | 156 |
| 50%, free mass | mass3 | 80.906 | 78.650 | 162 |
| 50%, fixed mass with pooling | gallerypool3 | 80.478 | 78.260 | 160 |

Releasing the correct-class probability outperformed the matched fixed-mass objective by 0.668 mAP and 0.466 P. The improvement over `weight3` is 0.519 mAP and 0.351 P. It still trails `ident3` in both metrics.

## Matched learning rates

All four settings use a single forward pass per modality and sketch coefficient 1.5. The same 36 tests passed. `results/kd_ratecheck32_replay.json` contains the original evaluator scores from raw images.

| LR | Pooling | Checkpoint | mAP@200 | P@200 | Zero hits |
|---:|---|---|---:|---:|---:|
| 0.02 | no | small2 | 80.454 | 78.428 | 144 |
| 0.02 | yes | smallpool3 | 80.962 | 78.681 | 144 |
| 0.008 | no | tiny2 | 80.074 | 77.946 | 128 |
| 0.008 | yes | tinypool2 | 80.050 | 77.963 | 143 |

Pooling improves both metrics at .02 (+0.508 mAP and +0.253 P) but has mixed effects at .008 (-0.023 mAP and +0.017 P).

## Sharing deep prompt information

The extra sketch text objective uses the unmodified sketch. Only this auxiliary branch changes how the final six layers obtain prompts. Retrieval continues to use the original prompt banks. Colab passed 39 tests. The original evaluator replayed the selected checkpoints in `results/kd_exchangecheck32_replay.json`.

| Change to sketch tokens | Checkpoint | mAP@200 | P@200 | Zero hits |
|---|---|---:|---:|---:|
| Replace mean with photo mean | center2 | 80.294 | 77.877 | 151 |
| Move halfway to photo mean | mean2 | 80.266 | 78.101 | 160 |
| Use all photo tokens | swap1 | 79.734 | 77.507 | 138 |

Swapping tokens stopped after the second epoch because its score declined. None of these variants improved over `ident3`.

## Propagating prompt responses

`resp` adds a normalized response from the preceding block to each fresh prompt. `read` uses the final block prompt tokens to predict the shared distribution over alternative categories. `guide` combines both. Propagation changes the visual forward pass at retrieval and is tracked separately. We verified that prompt responses reset between images and replay reloads the coefficient from each checkpoint. All 41 Colab tests passed. See `results/kd_carrycheck32_replay.json`.

| Checkpoint | mAP@200 | P@200 | Zero hits |
|---|---:|---:|---:|
| resp1 | 80.058 | 77.945 | 114 |
| read3 | 80.420 | 78.044 | 146 |
| guide1 | 80.187 | 77.871 | 116 |

Both configurations with propagation peaked in epoch one and stopped after the next evaluation. The readout alone improved through epoch three but remained below the matched `once3` control.

## Conditional transfer within a class

Each image receives a text target averaged with the opposite modality over examples of the same training class. All teacher similarities are computed from cached features. The same 42 tests and original image replay passed on Colab. See `results/kd_neighborcheck32_replay.json`.

| Weights for the other modality | Checkpoint | mAP@200 | P@200 | Zero hits |
|---|---|---:|---:|---:|
| Uniform | uniform3 | 80.952 | 78.690 | 163 |
| Similarity, T=.03 | neigh3 | 80.748 | 78.534 | 175 |
| Similarity, T=.01 | nearest3 | 80.923 | 78.758 | 159 |

The sharp conditional target increases P by 0.068 but reduces mAP by 0.030 relative to a class average. This is insufficient evidence to favor matching nearby instances.

## Separate learning rates for sketch and photo prompts

All four trials use original images and sketch weight 1.5. All 42 tests and the raw-image replay passed on Colab. See `results/kd_splitcheck32_replay.json`.

| Sketch LR | Photo LR | Pooling | Checkpoint | mAP@200 | P@200 | Zero hits |
|---:|---:|---|---|---:|---:|---:|
| .05 | .005 | no | slowph3 | 80.028 | 77.855 | 153 |
| .05 | .005 | yes | slowphpool2 | 80.610 | 78.549 | 163 |
| .02 | .08 | no | slowsk2 | 80.185 | 78.211 | 149 |
| .02 | .08 | yes | slowskpool2 | 80.745 | 78.523 | 141 |

Pooling improves both learning-rate pairs. Neither pair exceeds the one-pass pooling control at a shared LR of .05.

## Patch-level text evidence

Patch scores measure affinity to seen-class text in the final visual block. The teacher and student grids are aligned by patch overlap on the original input. The teacher cache is checked against the original embedding for every training sketch. Every student run keeps the original global retrieval loss. All 44 Colab tests passed. See `results/kd_patchcheck32_replay.json`.

| Text anchors | Checkpoint | mAP@200 | P@200 | Zero hits |
|---|---|---:|---:|---:|
| All seen classes | region2 | 80.488 | 78.403 | 143 |
| Correct class only | classmap3 | 80.232 | 77.939 | 169 |
| All classes with shared alternatives | regionpool2 | 80.515 | 78.310 | 158 |

The full set outperforms the training label alone. Adding patch supervision to `once3` lowers both aggregate scores.

## AdamW controls

With three prompts and 1.5 sketch weight, both .001 configurations peaked at epoch two. Both .0003 configurations peaked at epoch one. Adding the pooled alternatives term improved precision at .0003 by 0.136 points and reduced it at .001 by 0.046 points. All four runs stopped at the next evaluation.

All 44 tests passed on Colab. See `results/kd_adamcheck32_replay.json` for raw-image verification.

| Setting | Checkpoint | mAP@200 | P@200 | Zero hits |
|---|---|---:|---:|---:|
| .001 | adam2 | 80.288 | 78.232 | 141 |
| .001 with alternatives | adampool2 | 80.329 | 78.185 | 162 |
| .0003 | fine1 | 80.217 | 78.093 | 119 |
| .0003 with alternatives | finepool1 | 80.319 | 78.229 | 132 |

## Geometric text contrasts

We encode pairs of shape adjectives in both text spaces and distill the projected contrasts. All three variants use the same 1.5 sketch weight, three tokens and LR .05. Relative to the matched single-pass alternatives checkpoint `once3`, adding the geometric targets reduced mAP by 0.812 points and precision by 0.903 points.

All 45 tests passed on Colab. See `results/kd_shapecheck32_replay.json` for raw-image verification.

| Setting | Checkpoint | mAP@200 | P@200 | Zero hits |
|---|---|---:|---:|---:|
| Individual targets | shape2 | 79.886 | 77.640 | 139 |
| Pair-averaged targets | shared2 | 79.842 | 77.629 | 156 |
| Individual targets with alternatives | shapepool3 | 80.108 | 77.717 | 167 |

## Image-conditioned late prompts

A frozen projection reads the class token at block 8. Its back-projection changes the last four prompts at a strength of .15 in units of prompt standard deviation. At inference the adjustment depends on the image only. We place the shared alternatives term at either block 8 or the output, retaining full-class text and domain objectives at the output. All runs use LR .05 and three tokens. Compared with `once3`, `feedend2` changes zero-hit queries from 176 to 143. Fast precision improves on 10 of 21 classes. The largest gain is seagull (+10.97 points) and the largest loss is bat (-7.57). These are single-seed comparisons with checkpoint selection on unseen classes.

All 47 tests passed on Colab. See `results/kd_feedbackcheck32_replay.json` for raw-image verification.

| Setting | Checkpoint | mAP@200 | P@200 | Zero hits |
|---|---|---:|---:|---:|
| Block 8 with feedback | feedmid2 | 80.323 | 78.097 | 140 |
| Output with feedback | feedend2 | 80.932 | 78.764 | 143 |
| Block 8 without feedback | onlymid1 | 79.598 | 77.357 | 126 |

## Strength and temperature of the alternatives loss

All four runs use a single pass, LR .035, three visual prompts and a sketch coefficient of 1.5. The strongest transfer setting improved mAP by 0.447 points and P by 0.345 over its matched control. All four reached their best joint score at epoch two. The stronger term also increased the number of zero-hit queries, from 128 to 155.

All 47 tests passed on Colab. See `results/kd_intensitycheck32_replay.json` for raw-image verification.

| Setting | Checkpoint | mAP@200 | P@200 | Zero hits |
|---|---|---:|---:|---:|
| Weight .25 and T .022 | cooler2 | 80.637 | 78.513 | 170 |
| Weight .75 and T .035 | firmer2 | 80.919 | 78.724 | 155 |
| Weight .25 and T .035 | regular2 | 80.538 | 78.496 | 149 |
| No alternatives | reference2 | 80.472 | 78.379 | 128 |

## 2 tokens per visual block

Both runs use LR .05, sketch weight 1.5, and 2 tokens per branch in each of the twelve visual layers. Only the pooled variant adds the .25 shared alternatives term at temperature .035.

All 47 tests passed on Colab. See `results/kd_twocheck32_replay.json` for raw-image verification.

| Setting | Checkpoint | mAP@200 | P@200 | Zero hits |
|---|---|---:|---:|---:|
| With alternatives | twopool2 | 81.391 | 78.970 | 138 |
| Full-class text only | two2 | 81.149 | 78.873 | 147 |

With two tokens, the shared term adds 0.242 mAP and 0.097 P and reduces the zero-hit count by nine. Both configurations peak in epoch two. In `twopool2`, 46,046 of the slots retrieved for window sketches contain doors. In the opposite direction, door sketches retrieve 32,673 window photos. These counts include repeated retrievals of the same gallery items across queries. Saw remains the lowest-precision class at 50.3 percent. The two-token checkpoint has higher mAP than `ident3` and lower precision.

## 4 tokens per visual block

Both runs use LR .05, sketch weight 1.5, and 4 tokens per branch in each of the twelve visual layers. Only the pooled variant adds the .25 shared alternatives term at temperature .035.

All 50 tests passed on Colab. See `results/kd_fourcheck32_replay.json` for raw-image verification.

| Setting | Checkpoint | mAP@200 | P@200 | Zero hits |
|---|---|---:|---:|---:|
| With alternatives | fourpool3 | 80.354 | 78.065 | 171 |
| Full-class text only | four2 | 80.162 | 77.990 | 143 |

## Text-to-image rankings with category-paired teacher scores

In each text column we mask images of that category, then normalize over the remaining batch. Paired targets combine teacher logits from a sketch and a photo sampled independently within a category. The independent target is the earlier column ranking control at the new temperature .035 and two tokens. Row targets use the shared alternatives loss. All added terms have coefficient .25. The matching row-only baseline is `twopool2`.

All 50 tests passed on Colab. See `results/kd_columnscheck32_replay.json` for raw-image verification.

| Setting | Checkpoint | mAP@200 | P@200 | Zero hits |
|---|---|---:|---:|---:|
| Paired columns and rows | dualkd2 | 80.842 | 78.590 | 143 |
| Paired columns only | colkd2 | 81.294 | 78.949 | 151 |
| Independent columns and shared rows | unpaired2 | 81.121 | 78.830 | 156 |

## Branch temperatures with two tokens

Teacher and student share each branch temperature. The two middle rows form a paired comparison at photo temperature .05. The alternatives temperature is fixed at .035 with coefficient .25, and all runs use sketch weight 1.5.

All 52 tests passed on Colab. See `results/kd_branchcheck32_replay.json` for raw-image verification.

| Setting | Checkpoint | mAP@200 | P@200 | Zero hits |
|---|---|---:|---:|---:|
| Both .02 with alternatives | photoequal3 | 79.971 | 77.759 | 135 |
| Sketch .02, photo .05 with alternatives | photomid2 | 80.862 | 78.624 | 143 |
| Sketch .02, photo .05 without alternatives | photoref2 | 80.800 | 78.617 | 124 |
| Sketch .03, photo .05 with alternatives | sketchsoft2 | 80.452 | 78.222 | 136 |

## Sharing one of two prompt tokens

Project the first token of each branch onto a common vector after each SGD step. Both branches keep a private second token. Independent comparisons are `two2` and `twopool2`. The last six tied blocks leave 32,256 free parameters. Tying all twelve leaves 27,648. LR .05, sketch coefficient 1.5.

All 54 tests passed on Colab. See `results/kd_tiedcheck32_replay.json` for raw-image verification.

| Setting | Checkpoint | mAP@200 | P@200 | Zero hits |
|---|---|---:|---:|---:|
| Late six with alternatives | tiedpool2 | 79.704 | 77.613 | 148 |
| Late six without alternatives | tiedref2 | 79.222 | 77.097 | 131 |
| All twelve with alternatives | tiedall2 | 80.439 | 78.408 | 151 |

## Class means and instance residuals

Each seen category has one mean teacher logit vector per modality. The target uses their midpoint plus a fraction of the individual example deviation from its own modality mean. We drop the true class before normalization. This keeps each example independent of its random same-class partner in the added term. Compare with `twopool2` and `two2`.

All 54 tests passed on Colab. See `results/kd_withincheck32_replay.json` for raw-image verification.

| Setting | Checkpoint | mAP@200 | P@200 | Zero hits |
|---|---|---:|---:|---:|
| Full residual | ownres2 | 81.099 | 78.802 | 137 |
| Half residual | halfres2 | 81.200 | 78.873 | 140 |
| Class mean only | meanres2 | 81.134 | 78.910 | 153 |

## Paired failure analysis on the unseen queries

`src/failure_audit.py` compares the same 12,694 sketches against the same 12,552 photos. Diagnostics use fast cosine ranking. The official metrics remain those of the raw-image replays. A miss means the teacher reaches P@200 of at least .80 and the student falls below .20. A reversal swaps the conditions. A shallow match means rank one is correct while fewer than 100 of the top 200 are correct.

| Checkpoint | Misses | Reversals | Shallow matches | First hit after 20 when teacher hits at 1 |
|---|---:|---:|---:|---:|
| teacher | 0 | 0 | 229 | 0 |
| ident3 | 583 | 108 | 613 | 345 |
| twopool2 | 582 | 95 | 689 | 348 |
| two2 | 580 | 95 | 681 | 361 |
| colkd2 | 594 | 96 | 636 | 348 |
| depthmass2 | 584 | 102 | 638 | 341 |
| masslarge2 | 583 | 94 | 648 | 351 |

For `depthmass2`, 65 giraffe sketches that the teacher retrieves well fall below .20 student precision. Among their 13,000 returned photos, 7,091 are cows. The scalar calibration preserves the relative probabilities of the incorrect classes. This motivates measuring whether transferring the identities of the competing classes can help. The class names in this analysis never enter training.

`results/kd_32direction.json` and `results/kd_32fraction.json` contain training-time scores. At epoch 2, `apmass` reached 81.489 mAP and 79.185 P using teacher AP@200 instead of precision. These two studies lack a separate raw-image replay here and do not enter the verified leaderboard. `masslarge2` above is a diagnostic from saved features.

In `ident3`, 104 of the 583 misses are seagulls. For `twopool2` the count drops to 68 while mouse misses rise from 51 to 80. The biggest cumulative teacher advantages for `ident3` are seagull, saw and scissors. The two-token configuration still struggles with broad coverage of the top 200. Class-level data are in `results/query_audit.json`. The failure counts overlap and should not be added.

Across the 1,038 sketches where `twopool2` has P@200 below .20, `colkd2` also falls below .20 on 937 and `ident3` on 772. Only 34 of the 1,038 reach .80 with `ident3`. In `results/paired_comparison.json`, rows denote the sketch checkpoint and columns denote the photo checkpoint. Off-diagonal combinations are diagnostics only. They do not enter checkpoint selection.

## Opposing patch evidence in the prompt pair

At each selected block the two prompts define an axis. Similarity to the axis and its negative produces two patch distributions per image. Their difference adds opposite signed offsets to the prompts. The inference pass uses no text, gallery labels or other queries. LR .05, sketch weight 1.5 and two independent tokens. The unconditioned controls are `two2` and `twopool2`.

All 61 tests passed on Colab. See `results/kd_contrastcheck32_replay.json` for raw-image verification.

| Setting | Checkpoint | mAP@200 | P@200 | Zero hits |
|---|---|---:|---:|---:|
| Last six, .15 with alternatives | contrastpool2 | 79.820 | 77.936 | 159 |
| Last six, .15 without alternatives | contrastref2 | 80.386 | 78.205 | 153 |
| Twelve, .05 with alternatives | contrastlow2 | 80.443 | 78.367 | 164 |

## Calibration of sketch text targets using teacher retrieval

For each training sketch the teacher ranks the entire seen photo bank. Its P@200 either adjusts the teacher probability of the true class while preserving the odds of the alternatives, or weights the full-class sketch loss. Trust uses normalized precision. Gap uses normalized one plus the positive difference between teacher precision and student text confidence. Compare with `twopool2`. No extra computation at inference.

All 61 tests passed on Colab. See `results/kd_depthcheck32_replay.json` for raw-image verification.

| Setting | Checkpoint | mAP@200 | P@200 | Zero hits |
|---|---|---:|---:|---:|
| 25% probability interpolation | depthmass2 | 81.430 | 79.119 | 142 |
| Trust weighting | depthtrust3 | 80.844 | 78.634 | 182 |
| Gap weighting | depthgap3 | 81.094 | 78.827 | 163 |

## Shared output prompts

A shared dictionary of 32 learned directions adds 16,384 parameters to the two-token student. Centered softmax weights produce an update tangent to the image embedding. Both branches use the same dictionary and no test-time labels or gallery statistics. Compare with `twopool2` and `two2`.

All 61 tests passed on Colab. See `results/kd_outpromptcheck32_replay.json` for raw-image verification.

| Setting | Checkpoint | mAP@200 | P@200 | Zero hits |
|---|---|---:|---:|---:|
| Strength .25 with alternatives | outpool2 | 80.558 | 78.165 | 148 |
| Strength .25 without alternatives | outref2 | 80.429 | 78.172 | 135 |
| Strength .75 with alternatives | outstrong3 | 79.435 | 77.364 | 165 |

## Relative weights with two tokens

LR .05, two independent prompts at all twelve blocks, sketch and photo temperatures .02 and .15. The shared alternatives term uses .035. The three runs with sketch coefficient 2 form a direct weight comparison. Compare against `two2` and `twopool2` at sketch coefficient 1.5.

All 61 tests passed on Colab. See `results/kd_scalecheck32_replay.json` for raw-image verification.

| Setting | Checkpoint | mAP@200 | P@200 | Zero hits |
|---|---|---:|---:|---:|
| Sketch 2, alternatives .25 | sketchup3 | 80.703 | 78.512 | 169 |
| Sketch 2, full class only | sketchref3 | 80.796 | 78.508 | 159 |
| Sketch 1.5, alternatives .75 | poolup2 | 80.678 | 78.353 | 156 |
| Sketch 2, alternatives .75 | bothup2 | 80.632 | 78.500 | 161 |

## What is missing from the student

`results/paired_pool.json` reports paired fast precision diagnostics. For `pool3`, disabling the sketch prompts reduces P from 78.65 to 55.48. Disabling the photo prompts gives 75.45. Both branches frozen give 33.84. The teacher has P at least .8 on 615 queries where `pool3` scores below .2. The largest teacher advantages by class occur on saw (+26.43), seagull (+25.12) and door (+24.87).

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

Open [Sketchy_B32.ipynb](Sketchy_B32.ipynb) in Colab with an A100 80 GB. The default run uses `kd_32depth/depthmass`. Place the private teacher cache in `MyDrive/KD-SBIR-A100/zs_export.ckpt`. The notebook checks its SHA-256, downloads Sketchy via KaggleHub, saves the revision, configuration and prompt checkpoints to Drive, and re-encodes the selected student from raw images. Local unit test code is in `tests/`. All training and evaluation for this study run on Colab. No dataset, prompt weights or teacher weights are published.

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

`src/transport.py` uses an orthogonal Procrustes fit on epoch-one training views from both branches. It aligns frozen teacher representations with unprompted student coordinates. Requiring agreement in the complement of the text span performed worse than transferring all projected features. Increasing the number of tokens reversed the gain from pooling. The later two-token study reached 81.391 mAP and 78.970 P with shared alternatives. It exceeds the matched three-token single-pass setting by 0.471 mAP and 0.350 P.
