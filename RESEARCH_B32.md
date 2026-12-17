# What survives a change of drawing in CLIP retrieval?

Exploratory experiments on Sketchy-Ext split 2, 17-18 December 2026. All student training and retrieval evaluation ran on Colab G4. The student is CLIP ViT-B/32 with two independent deep prompt tokens per branch at each of 12 layers. We reused the same frozen DFN5B teacher features. We kept the original sketch-to-photo symmetric KL at temperature 0.07 with coefficient 2. There are no new transforms or inference inputs. We selected epochs on 21 unseen categories. Those categories have influenced model development, so the scores are exploratory. A confirmatory evaluation requires a fresh held-out split or dataset and a frozen recipe.

## Related work and claims to avoid

* [Wang et al., ACM MM 2022, PSKD](https://www.sigmm.org/opentoc/MM2022-TOC) rebuild the teacher signal using learned category prototypes and their correlations. The proceedings explicitly describe Transformer teachers. Filtering a teacher by class confidence or simply switching to CLIP is a weak distinction.
* [TinyCLIP, ICCV 2023](https://arxiv.org/abs/2309.12314) transfers affinities. [CLIP-KD, CVPR 2024](https://arxiv.org/abs/2307.12732) compares feature, relational, gradient and contrastive supervision. [CLIP-RD, 2026 preprint](https://arxiv.org/abs/2603.25383) studies relations across teacher and student modalities. Additional similarity matrices alone are weak evidence of novelty.
* [DisAmb, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhou_Modeling_the_Visual_Ambiguity_of_Human_Sketches_CVPR_2026_paper.pdf) already addresses ambiguous supervision and separates structure from appearance. [StyleMeUp](https://arxiv.org/abs/2103.15706) addresses drawing style in category and instance retrieval. [Cross-Modal Fusion Distillation](https://arxiv.org/abs/2210.10486) uses cross-modal pairs to form fused representations. Pairing, an invariance goal or consensus averaging alone cannot establish novelty.

## Does a decomposition of cross-domain scores help?

For each branch, split a unit feature into its projection onto differences of normalized class texts and its orthogonal remainder. This gives `s = u + r` for sketches and `p = v + q` for photos. All four teacher and student text banks have contrast rank 103. A raw dot product is the sum of `u.v`, `r.v`, `u.q` and `r.q`. A constructed example in `tests/test_interactions.py` keeps both native text distributions and all sketch-photo scores fixed while reversing both mixed terms. This is a representational ambiguity. It does not establish that reproducing the teacher decomposition is useful.

The student matches row-centered score matrices by cosine distance. Mixed uses separate channels for `r.v` and `u.q`. Signed takes their difference. Raw matches the original score and residual uses `r.q`. The extra term has coefficient 0.25 inside the modality objective. The domain term is unmodified.

| Selected student | mAP@200 | P@200 | Zero hits | P below .20 |
|---|---:|---:|---:|---:|
| basepair2 | 81.276 | 78.967 | 138 | 1006 |
| pairmixed2 | 80.986 | 78.653 | 143 | 1080 |
| pairsigned2 | 80.956 | 78.683 | 146 | 1049 |
| pairraw3 | 81.113 | 78.666 | 163 | 1017 |
| pairresidual2 | 81.324 | 78.949 | 140 | 1013 |
| pairap2 | 80.774 | 78.569 | 141 | 1074 |

[Logs](results/kd_32pair.json) and [original-image replay](results/kd_paircheck32_replay.json). All 72 tests passed. Against basepair2, pairmixed2 raised saw precision by 2.79 points but reduced mouse by 4.09 and bat by 3.40. It increased the number of queries below .20 precision from 1006 to 1080. The residual control gained only 0.048 mAP and lost 0.019 P. None of these experiments improved both metrics. The stronger AP + pooling recipe scored 81.376 / 79.066 in [the earlier matched G4 run](results/kd_witnesscheck32_replay.json), compared with 80.774 / 78.569 when combined with the mixed loss.

## Reference photographs as a diagnostic

We matched sketch filename stems within each seen category to an actual reference photo. 57,585 of 57,587 sketches had another drawing of the same reference, across 10,398 references. This is extra instance supervision. Unique sketches retain the original target in the direct experiment. Sketches need not be independent across authors.

Each training sketch supplied a teacher vector of 104 centered sketch-text scores. The direct experiment averaged that vector equally with the mean of the other drawings of its reference. A control permuted group membership within category, preserving group sizes. The prediction experiments fit ridge regression in four folds with disjoint seen classes to predict the other drawings' mean. Held-out classes here belong to the training split. All five runs used seed 42 and two epochs. All 74 tests passed.

| Student | mAP@200 | P@200 | Zero hits | P below .20 |
|---|---:|---:|---:|---:|
| drawbase2 | 81.276 | 78.967 | 138 | 1006 |
| drawsame2 | 80.637 | 78.521 | 147 | 1036 |
| drawshuffle2 | 80.920 | 78.714 | 136 | 1032 |
| drawsamepredict2 | 80.429 | 78.046 | 127 | 1076 |
| drawshufflepredict2 | 80.392 | 77.977 | 132 | 1096 |

[Logs](results/kd_32draw.json) and [replay](results/kd_drawcheck32_replay.json). Drawings from the same photo are closer in teacher text scores than random within-category controls. The direct same-reference target nevertheless lost 0.283 mAP and 0.193 P to its shuffled control. Ridge prediction increased held-class mean square error from 0.000347 to 0.000522 compared with using the original drawing. It reduced zero hits from 138 to 127 but increased low-precision queries from 1,006 to 1,076. Bat fell 6.91 precision points. Retire these two forms of averaging.

## Can text supervision leave retrieval intact?

[PromptKD](https://arxiv.org/abs/2403.02781) transfers predictions using stored text representations. [SpLIP](https://arxiv.org/abs/2407.04207) exchanges visual and textual prompts for retrieval. [ProGrad](https://arxiv.org/abs/2205.14865) uses alignment with the gradient of a reference KL. [Kang et al.](https://openaccess.thecvf.com/content/ICCV2025/papers/Kang_Dynamic_Multi-Layer_Null_Space_Projection_for_Vision-Language_Continual_Learning_ICCV_2025_paper.pdf) project VLM parameter updates for continual learning. Gradient projection itself has substantial precedent.

The new constraint acts on the entire centered sketch-by-photo score matrix. With unit features S and P, the first-order effect of a feature update is dS P^T + S dP^T. Free projects the language gradient away from directions that affect this matrix. Forward additionally allows a nonnegative step towards the teacher scores after row centering. Line allows either sign. Half takes the mean of the original and forward gradients. These are approximate local constraints with regularization for repeated gallery features. They do not guarantee the same response after backpropagation through shared prompts and an SGD update. The loss value and domain gradients remain unchanged. An initial test caught the use of a projection identity that fails with ridge regularization. Correcting the denominator passed all 76 tests without changing tolerances.

| Student | mAP@200 | P@200 | Zero hits | P below .20 |
|---|---:|---:|---:|---:|
| pathbase2 | 81.276 | 78.967 | 138 | 1006 |
| pathforward2 | 79.555 | 77.115 | 145 | 1171 |
| pathfree2 | 80.389 | 77.719 | 140 | 1080 |
| pathline2 | 79.633 | 77.239 | 139 | 1145 |
| pathhalf2 | 80.464 | 78.127 | 120 | 1028 |

[Logs](results/kd_32flow.json) and [replay](results/kd_flowcheck32_replay.json). The half update reduced zero hits by 18 but added 22 low-precision queries. Mouse improved by 3.00 points while raccoon lost 7.52 and bat lost 6.65. The strict forward update lost 14.99 points on bat. The small gain on one diagnostic does not justify keeping this constraint.

## Which text directions reverse a photo ranking?

[D3still](https://openaccess.thecvf.com/content/CVPR2024/papers/Xie_D3still_Decoupled_Differential_Distillation_for_Asymmetric_Image_Retrieval_CVPR_2024_paper.pdf) already distills score differences in a teacher shortlist. [SeCo-SBIR](https://arxiv.org/abs/2608.03120) couples text and vision prompts and uses a perturbed reference branch. We test the response of a score difference to a shared vector of text coefficients. There is no change to the image or the inference rule.

For unit sketch q and gallery difference d = p1 - pj, let T hold centered, normalized pairs of seen class prompts, each formed from the sum of the two template vectors before centering. The intercept is m = q.d. The tangent response is b = T(d - m q). Under a tangent edit, the sign of the renormalized margin is exactly the sign of m + 0.5 b.z. The flat comparison instead uses b = T d. The loss is the angle between teacher and student vectors [m, 0.5 b] divided by pi. This equals a disagreement probability under isotropic homogeneous coefficients, equivalent to a multivariate Cauchy edit after dividing by the intercept coordinate. This mathematical probe does not model how people edit sketches. We compare the first teacher photo against the next 16 in a batch. The permutation control shifts the student concept columns by one, leaving the intercept and candidates fixed. A ranking gain that survives permutation would weaken the interpretation that concept identity matters.

| Student | mAP@200 | P@200 | Zero hits | P below .20 |
|---|---:|---:|---:|---:|
| editbase2 | 81.276 | 78.967 | 138 | 1006 |
| edittangent2 | 81.166 | 78.856 | 141 | 1006 |
| editpermute2 | 80.922 | 78.620 | 141 | 1015 |
| editflat2 | 81.093 | 78.876 | 142 | 1004 |
| editslope2 | 81.267 | 78.999 | 133 | 1012 |
| editreverse2 | 81.156 | 78.903 | 139 | 1001 |

[Logs](results/kd_32edit.json) and [original-image replay](results/kd_editcheck32_replay.json). All 78 tests passed. At epoch 2, edittangent exceeded the shifted control by 0.244 mAP and 0.235 P, yet fell below the unmodified baseline by 0.110 mAP and 0.111 P. Editslope dropped the intercept, leaving an angle between response vectors alone. It gained 0.032 P and lost 0.009 mAP against the baseline. Raccoon lost 5.65 precision points while seagull gained 2.98. The next experiment tests the permutation control for slope directly. No evidence yet warrants an improvement claim.

## Do the two text templates define a useful rotation?

For each seen class, let a be the unit sketch text and v the orthonormalized photo text after removing a. For query q and gallery difference d, the derivative of the margin under a rotation from a towards v is (q.a)(d.v) - (q.v)(d.a). The student and teacher match the angle between their derivative vectors across classes. The centered variant removes the template mean before constructing each plane. A one-column cyclic shift of student responses tests dependence on class correspondence. All 80 tests passed including the finite difference and degenerate plane checks. This is one seed, with two epochs and unseen checkpoint selection.

| Student | mAP@200 | P@200 | Zero hits | P below .20 |
|---|---:|---:|---:|---:|
| rollcontrol2 | 81.276 | 78.967 | 138 | 1006 |
| sensitivity2 | 81.267 | 78.999 | 133 | 1012 |
| sensitivityroll2 | 81.000 | 78.625 | 140 | 1044 |
| plane2 | 80.626 | 78.122 | 131 | 1053 |
| planeroll2 | 80.413 | 78.180 | 136 | 1031 |
| planecontrast2 | 81.208 | 78.821 | 151 | 1036 |
| planecontrastroll2 | 81.252 | 78.879 | 127 | 1020 |
| apcontrol2 | 81.376 | 79.066 | 135 | 1020 |
| applane2 | 80.856 | 78.447 | 143 | 1022 |
| apresponse2 | 81.265 | 78.876 | 125 | 1037 |

[Training log](results/kd_32plane.json) and [raw-image replay](results/kd_planecheck32_replay.json). Sensitivity beat its shifted control by 0.267 mAP and 0.374 P, but was effectively tied with removing the term. The centered rotation fell below its shifted control on both metrics. AP plus rotation lost 10.91 precision points on cabin relative to the AP control. AP plus sensitivity reduced zero hits from 135 to 125 but increased queries below .20 from 1,020 to 1,037. Neither extension improved the AP control. Retain the previous checkpoint.

## Which gallery photos convey the same concepts?

In the [query audit](results/query_audit.json), 638 of 12,694 sketches for depthmass2 retrieved the correct category first yet fewer than 100 correct photos in the first 200. The teacher had 229 such queries. For the student, 140 were saw and 90 were window. Separately, 584 sketches scored at least .80 P for the teacher and below .20 for the student. These two sets can overlap.

We test whether matching the semantic composition of a retrieved set helps. A queue holds 8,192 paired teacher and student photo features from the seen split. Student photo features are detached and can be 127 updates old. Teacher and student each use a sigmoid threshold with total inclusion mass 22. A bisection solves for the threshold and implicit differentiation accounts for its movement. Each photo contributes the same teacher distribution over 104 photo texts in both systems. The auxiliary symmetric KL compares the two pooled distributions and backpropagates only to the student sketch. The true category is unused in this extra term. The original domain loss is identical across runs.

Roll shifts the photo-to-language assignment by one slot on both sides, ID compares slot weights directly and Soft uses softmax pooling. The last three runs start with AP calibration and use no extra term, weight .25 or weight .06, respectively. The results below use the original evaluator, with diagnostics collected separately. All 83 tests passed on Colab.

| Student | mAP@200 | P@200 | Zero hits | P below .20 |
|---|---:|---:|---:|---:|
| setbase2 | 81.276 | 78.967 | 138 | 1006 |
| setlang2 | 81.133 | 78.867 | 143 | 997 |
| setroll2 | 81.228 | 78.901 | 136 | 1008 |
| setid2 | 81.249 | 78.844 | 135 | 1028 |
| setsoft2 | 81.251 | 78.957 | 139 | 1001 |
| setap2 | 81.376 | 79.066 | 135 | 1020 |
| setaplang2 | 81.342 | 79.049 | 134 | 1025 |
| setlight2 | 81.398 | 79.081 | 132 | 1018 |

[Training log](results/kd_32set.json) and [raw-image replay](results/kd_setcheck32_replay.json). Light gained 0.022 mAP and 0.015 P over AP alone, with three fewer zero hits and two fewer queries below .20. At weight .25, adding the loss reduced both metrics with or without AP. The language loss without AP lost to the shifted control. With one seed, two epochs and no shifted control matched at .06, there is insufficient evidence for a semantic effect. Keep depthmass2.

## What changes across two drawings of one photo?

The same-reference experiment uses extra instance metadata in training. We match the filename prefix of each seen drawing to the reference photo in the same category and take a different drawing of that reference, cycling partners by epoch. The first pairing covers 57,585 sketches. Shuffling reference assignments within each class leaves 1,302 accidental matches in the first pairing. No second drawing is needed for inference.

For two unit sketch features a and b, a gallery G of unit batch photo features and a centering matrix H, the teacher supplies the change in all centered scores (a - b) G^T H. For the student, insert a projector U^T U between the sketch difference and G^T. U has 56 orthonormal rows derived from 32 shape and 24 part contrasts, with sketch and photo CLIP prompts averaged before symmetric orthogonalization. We minimize one minus the cosine between these two score changes. This measures the change in all pairwise margins up to scale. It does not identify a causal change in one named part. A common rotation of the rows of U leaves the loss unchanged.

The term is added to modality KD before its outer factor of two. The control uses AP calibration. Roll permutes projected photo coordinates alone. Random uses a fixed orthonormal frame with the same dimension. Raw uses all 512 dimensions. The two text runs at .05 repeat seed 42.

| Student | Extra weight | mAP@200 | P@200 | Zero hits | P below .20 |
|---|---:|---:|---:|---:|---:|
| changebase2 | 0 | 81.376 | 79.066 | 135 | 1020 |
| changetext2 | 0.25 | 81.340 | 79.100 | 138 | 1045 |
| changeshuffle2 | 0.25 | 81.083 | 78.873 | 146 | 1031 |
| changeroll2 | 0.25 | 81.385 | 79.065 | 132 | 1019 |
| changerand2 | 0.25 | 81.512 | 79.192 | 138 | 1026 |
| changeraw2 | 0.25 | 81.300 | 78.998 | 141 | 1031 |
| changeweak2 | 0.05 | 81.483 | 79.238 | 153 | 1017 |
| lowtext2 | 0.05 | 81.483 | 79.238 | 153 | 1017 |
| lowshuffle2 | 0.05 | 81.234 | 78.971 | 145 | 1022 |
| lowrandom2 | 0.05 | 81.372 | 79.077 | 132 | 1022 |
| lowroll2 | 0.05 | 81.351 | 79.010 | 157 | 1042 |
| lowraw2 | 0.05 | 81.371 | 79.057 | 142 | 1023 |

At .05, the text projector beats the four matched controls. At .25, a random frame beats the text frame. The same-seed repeat does not establish stability. See the [first replay](results/kd_changecheck32_replay.json) and [matched replay](results/kd_lowcheck32_replay.json).

## Which branch benefits from comparing drawings?

We separately control which student branch receives the auxiliary gradient by detaching the opposite embeddings. Both branches continue to receive the original domain and modality terms. The last three configurations hold sketch supervision fixed at .05 in the text subspace and apply .25 to the photo branch in the specified space. The table shows raw-image scores from [Colab G4](results/kd_directcheck32_replay.json).

| Run | Sketch | Photo | mAP@200 | P@200 | Zero hits | P below .20 |
|---|---|---|---:|---:|---:|---:|
| dirsk2 | text 0.05 | off | 81.397 | 79.114 | 132 | 1013 |
| dirph2 | off | text 0.05 | 81.573 | 79.265 | 140 | 1000 |
| dirrandom2 | off | random 0.25 | 81.420 | 79.137 | 153 | 1041 |
| dirstrong2 | text 0.25 | off | 81.237 | 78.935 | 135 | 1023 |
| dirsplit2 | text 0.05 | random 0.25 | 81.489 | 79.163 | 139 | 1026 |
| dirraw2 | text 0.05 | raw 0.25 | 81.453 | 79.128 | 140 | 1026 |
| dirtied2 | text 0.05 | text 0.25 | 81.535 | 79.278 | 144 | 1012 |

The selected epoch is 2 in all 19 runs. With one seed and a two-epoch cap, dirtied2 gained 0.160 mAP and 0.212 P over the AP control. Its 0.013 P advantage over dirph2 is too small to establish that updating both branches helps. Photo-only dirph2 achieved higher mAP and fewer failures. The experiment lacks a shuffled-pair control at these asymmetric weights.

The [paired audit](results/redraw_query_audit.json) uses saved training-time rankings, which can differ slightly from the evaluation on original images. Relative to changebase2, dirtied2 gained 5,517 hits across 12,694 queries. Correct-first queries with fewer than 100 hits dropped from 680 to 626. Of 135 zero-hit queries, 21 recovered. Another 30 lost every hit, including 29 with at most five hits before the change. Wheelchair gained 3,193 hits and window lost 1,856. This is evidence of a trade-off across categories.

## Strict different-reference controls

Every eligible row is paired with a drawing from another reference within its own class for the different-photo condition. All 57,585 eligible rows occur once on each side of the full permutation in both epochs. Training uses full batches. For both-branch variants, the auxiliary coefficients are .05 for sketch and .25 for photo. The photo-only variant uses .05 for photo. All 89 tests passed on Colab G4.

| Student | mAP@200 | P@200 | Zero hits | P below .20 |
|---|---:|---:|---:|---:|
| refdiff2 | 81.326 | 79.087 | 152 | 1027 |
| refphoto2 | 81.364 | 79.054 | 146 | 1053 |
| refrandom2 | 81.466 | 79.153 | 143 | 1024 |
| refroll2 | 81.575 | 79.269 | 144 | 1024 |
| refraw2 | 81.308 | 78.986 | 157 | 1049 |
| refsame2 | 81.535 | 79.278 | 144 | 1012 |

With both branches, pairing drawings of the same photo gained 0.209 mAP and 0.191 P over different references. With photo-only gradients, dirph2 gained 0.209 mAP and 0.211 P over refphoto2. Permuting the projected photo coordinates gained 0.040 mAP and lost 0.009 P relative to aligned coordinates. The evidence is stronger for shared references than for semantic correspondence. The deterministic repeat of dirtied2 uses the same seed. [Log](results/kd_32ref.json) and [replay](results/kd_refcheck32_replay.json).

## Three matched student seeds

Student initialization and order hashes in the [log](results/kd_32seed.json) match within each new seed and differ between them. The teacher, data split and original evaluator are fixed. Seed 42 and 137 selected epoch 2 in all five variants. Seed 271 selected epoch 1. Each cell gives mAP@200 / P@200. We report the mean of the three selected checkpoints for each method. No models are combined. See the [replays](results/kd_seedcheck32_replay.json).

| Method | 42 | 137 | 271 | Mean |
|---|---|---|---|---|
| base | 81.376 / 79.066 | 80.360 / 78.013 | 80.203 / 78.126 | 80.646 / 78.401 |
| same | 81.535 / 79.278 | 80.046 / 77.578 | 80.668 / 78.535 | 80.750 / 78.463 |
| diff | 81.326 / 79.087 | 80.056 / 77.729 | 80.412 / 78.229 | 80.598 / 78.348 |
| ph | 81.573 / 79.265 | 80.335 / 77.952 | 80.643 / 78.453 | 80.850 / 78.557 |
| roll | 81.575 / 79.269 | 80.737 / 78.450 | 80.710 / 78.405 | 81.007 / 78.708 |

Only the cyclic shift beats the AP control on both scores at all three seeds. It gains 0.361 mAP and 0.307 P on average, but increases zero hits in two seeds. The aligned model loses at seed 137. This weakens an interpretation based on matching the same named attribute. These comparisons use the unseen set for selection.

## Learning a map from previous batches

Student sketch differences and centered gallery features are projected onto the 56 directions. Maintain an exponential average of the cross moment between normalized sketch differences and normalized gallery rows weighted by the normalized teacher score change. Every 32 iterations use the orthogonal polar factor of the average for the next batches. The map receives no gradient and is absent from inference. We test matched, shifted, transpose and negated updates, two fixed permutations and different-reference pairs. The [training log](results/kd_32basis.json) records the identical initialization and batch orders. The [replay](results/kd_basischeck32_replay.json) uses original images.

| Student | mAP@200 | P@200 | Zero hits | P below .20 |
|---|---:|---:|---:|---:|
| axisfit2 | 81.399 | 79.183 | 141 | 1011 |
| axissham2 | 81.443 | 79.218 | 141 | 1026 |
| axisback2 | 81.486 | 79.252 | 138 | 1013 |
| axisneg2 | 81.387 | 79.127 | 139 | 1030 |
| axisperm2 | 81.442 | 79.174 | 142 | 1030 |
| axisrev2 | 81.288 | 79.044 | 153 | 1020 |
| axisdiff2 | 81.332 | 79.106 | 153 | 1047 |

The fitted map lost 0.045 mAP and 0.035 P to the shifted-target control. The transpose was best in this group and fell short of the fixed forward shift. The matched moment is not supported as the mechanism for the gain. All 91 tests passed on G4.

## Separating prompt initialization from sampling

We crossed student prompt initialization, sketch order and per-sketch photo sampling at seeds 42 and 271. The domain loss and teacher cache stayed fixed. Eight cyclic-shift runs trained for two epochs on G4. The log records two prompt initialization hashes, two sketch order sequences and four combined sample order sequences. The two all-matching runs reproduce both previously reported metrics exactly, though checkpoint files have different digests. We did not verify tensor equality between the files.

| Init | Order | Photos | Epoch | mAP@200 | P@200 | Zero hits |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 42 | 42 | 2 | 81.575 | 79.269 | 144 |
| 271 | 42 | 42 | 1 | 79.663 | 77.611 | 142 |
| 42 | 271 | 42 | 1 | 79.871 | 77.704 | 164 |
| 42 | 42 | 271 | 1 | 80.985 | 78.787 | 163 |
| 42 | 271 | 271 | 1 | 79.881 | 77.696 | 193 |
| 271 | 271 | 42 | 1 | 80.804 | 78.611 | 173 |
| 271 | 42 | 271 | 1 | 78.831 | 76.827 | 138 |
| 271 | 271 | 271 | 1 | 80.710 | 78.405 | 158 |

Seven of eight runs peaked after one epoch. At fixed epoch 2, averaging over photo draws and both initializations, runs with matching initialization and order seeds exceeded those with different seeds by 1.403 mAP and 1.396 P. This is a descriptive interaction for two values of each factor. It does not show a general benefit from equal seeds. [Training log](results/kd_32factor.json) and [replay](results/kd_factorcheck32_replay.json).

## Frozen CLIP details beyond the seen text contrasts

We remove the 103 directions of the 104 training class text contrasts separately for each branch. The student matches the remaining direction in frozen ViT-B/32. Photo targets use the original photo. Sketch targets use either the original sketch, the mean of other drawings of the same reference, or the mean from another reference of the same class. Full retains the entire original feature. The first four runs extend AP calibration and the last four extend the cyclic shift. The auxiliary coefficient before the modality multiplier is 1.0. All 94 tests passed on Colab G4.

| Student | mAP@200 | P@200 | Zero hits | P below .20 |
|---|---:|---:|---:|---:|
| keepsame2 | 79.937 | 77.612 | 125 | 1064 |
| keepdifferent2 | 79.830 | 77.500 | 111 | 1057 |
| keepself2 | 79.415 | 77.210 | 119 | 1103 |
| keepfull2 | 79.507 | 77.123 | 127 | 1081 |
| shiftsame2 | 79.951 | 77.584 | 123 | 1066 |
| shiftdifferent2 | 79.651 | 77.328 | 117 | 1082 |
| shiftself2 | 79.338 | 77.114 | 122 | 1107 |
| shiftfull2 | 79.462 | 77.074 | 133 | 1083 |

The mean cosine was .953 for same-reference targets and .936 for different references. All variants lost on both scores against their own control. Fewer complete misses coincided with more sketches below .20 precision. No checkpoint was replaced. [Log](results/kd_32keep.json) and [replay](results/kd_keepcheck32_replay.json).

## Do changes in text scores predict changes in retrieval?

For each pair of sketches of a training photo, we compute the teacher difference vector and its scores against 104 centered sketch texts. The averaged outer product gives a linear map from a teacher gallery photo to the joint change of text and retrieval scores. We match this response using centered student photo scores against student sketch texts. Only the photo branch receives this extra gradient. All 96 tests passed on Colab G4.

| Student | mAP@200 | P@200 | Zero hits | P below .20 |
|---|---:|---:|---:|---:|
| resppaired2 | 81.314 | 78.943 | 131 | 1045 |
| respidentity2 | 81.395 | 79.013 | 140 | 1031 |
| respdifferent2 | 81.330 | 79.002 | 128 | 1020 |
| respshuffle2 | 81.426 | 79.134 | 135 | 1011 |
| respshrink2 | 81.246 | 78.932 | 135 | 1029 |
| bothpaired2 | 81.337 | 79.001 | 134 | 1032 |
| bothshuffle2 | 81.348 | 79.093 | 146 | 1016 |
| respweak2 | 81.384 | 79.025 | 157 | 1047 |

The same and different reference maps have cosine .988. Shuffling the link between text and gallery responses beat the matched objective by 0.112 mAP and 0.191 P. The global statistic offers little evidence for reference specificity. [Log](results/kd_32response.json) and [replay](results/kd_responsecheck32_replay.json).

## Does the second epoch benefit from less redraw supervision?

We test a fivefold learning rate drop at the start of epoch two, a linear fade of the additional redraw gradient to zero through epoch two, or both. The domain and AP objectives are unchanged. Fixshift repeats the forward cyclic shift at constant learning rate. The AP-only drop control uses no redraw supervision. All 97 tests passed on Colab G4.

| Student | mAP@200 | P@200 | Zero hits | P below .20 |
|---|---:|---:|---:|---:|
| dropbase2 | 81.275 | 78.925 | 136 | 1051 |
| dropsame2 | 81.174 | 78.861 | 146 | 1039 |
| fadesame2 | 81.509 | 79.275 | 145 | 1014 |
| jointsame2 | 81.155 | 78.850 | 146 | 1038 |
| dropshift2 | 81.473 | 79.091 | 152 | 1051 |
| fadeshift2 | 81.517 | 79.230 | 144 | 1009 |
| jointshift2 | 81.417 | 79.059 | 146 | 1051 |
| fixshift2 | 81.575 | 79.269 | 144 | 1024 |

All eight selected epoch two. With the learning rate drop, the shifted model beat AP alone by 0.199 mAP and 0.166 P. The aligned model fell below AP alone. No schedule surpassed the previous best joint score. [Log](results/kd_32tide.json) and [replay](results/kd_tidecheck32_replay.json).

## Which photo pairs reverse order?

For each pair of drawings of the same seen photo, compare the teacher scores for every pair of photos in the batch. The target is half the difference of two signs, one per drawing. Positive and negative entries identify opposite directions of a reversal. An order preserved across drawings gives zero and a tie in one view contributes half a step. The student computes soft comparisons with tanh after normalizing score gaps by each drawing's score standard deviation. A cosine loss compares these changes in the 56-dimensional text subspace. The auxiliary term has gradient coefficients .05 and .25 on sketch and photo respectively before the outer modality multiplier. The original domain loss and inference remain unchanged.

| Student | mAP@200 | P@200 | Zero hits | P below .20 |
|---|---:|---:|---:|---:|
| swdir2 | 81.580 | 79.300 | 147 | 1005 |
| swshuffle2 | 81.497 | 79.202 | 145 | 1034 |
| swabs2 | 81.400 | 79.134 | 139 | 1025 |
| swcount2 | 81.424 | 79.153 | 144 | 1026 |
| swsmooth2 | 81.391 | 79.171 | 145 | 1043 |
| swraw2 | 81.324 | 78.969 | 134 | 1022 |
| swroll2 | 81.538 | 79.211 | 146 | 1031 |
| swplacebo2 | 81.438 | 79.107 | 140 | 1031 |
| swdiff2 | 81.446 | 79.161 | 140 | 1015 |

At seed 42, swdir2 beat the gallery permutation control by 0.083 mAP and 0.098 P. Relative to dirtied2, zero hits increased from 144 to 147 while the number below .20 fell from 1,012 to 1,005. All 99 tests passed. [Log](results/kd_32switch.json) and [replay](results/kd_switchcheck32_replay.json).

## Do signed reversals replicate across seeds?

Each cell gives mAP@200 / P@200 measured from original images. The teacher digest, student initialization and order of both sketches and photos match the respective controls for the two additional seeds. All four methods selected epoch two for 42 and 137 and epoch one for 271. A common evaluation split was used for tuning and checkpoint selection.

| Supervision | 42 | 137 | 271 | Mean |
|---|---|---|---|---|
| Signed reversals | 81.580 / 79.300 | 80.275 / 77.965 | 80.356 / 78.235 | 80.737 / 78.500 |
| Permuted gallery | 81.497 / 79.202 | 80.268 / 78.009 | 80.489 / 78.299 | 80.751 / 78.503 |
| Magnitude distribution | 81.424 / 79.153 | 80.383 / 78.036 | 80.289 / 78.207 | 80.699 / 78.465 |
| Different reference | 81.446 / 79.161 | 79.766 / 77.583 | 80.443 / 78.224 | 80.552 / 78.323 |

Signed reversals lose 0.014 mAP and 0.003 P on average to a gallery permutation. The seed 42 record does not establish that correspondence between teacher and student photo pairs caused the improvement. [Log](results/kd_32ordinal.json) and [raw-image replay](results/kd_ordinalcheck32_replay.json).

## Can a single sketch predict variation across drawings?

[ProbVLM](https://openaccess.thecvf.com/content/ICCV2023/papers/Upadhyay_ProbVLM_Probabilistic_Adapter_for_Frozen_Vison-Language_Models_ICCV_2023_paper.pdf) and [ProLIP](https://arxiv.org/abs/2410.18857) address uncertainty in image and text embeddings. [DisAmb](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhou_Modeling_the_Visual_Ambiguity_of_Human_Sketches_CVPR_2026_paper.pdf) uses ambiguity scores, masks and auxiliary tasks to address sketch and photo mismatch. Here the observable is which gallery scores co-vary across natural redraws. The hypothesis requires other drawings of a training photo to be more informative than randomly regrouped drawings of the same class.

For each training query, exclude the query itself. For each remaining sketch of that source photograph, center its teacher scores over the batch gallery. Take the sample covariance across those sketches. The 57,531 eligible queries have at least two other drawings. For text coordinates a of one student sketch and the column-centered matrix B of gallery coordinates, the student prediction is `B diag(a^2) B^T`. This would be the covariance from independent unit-variance multiplicative noise in each text coordinate. We compute it directly, without sampling. Remove the batch mean from unit-normalized matrices, then match their directions by cosine. Use the cached teacher and the original AP-based modality loss with pooled alternatives throughout.

| Seed 42, epoch 2 | mAP@200 | P@200 | Zero hits | P below .20 |
|---|---:|---:|---:|---:|
| Matched | 81.427 | 79.110 | 149 | 1,012 |
| Cycle gallery positions | 81.465 | 79.190 | 139 | 1,033 |
| Regroup within class | 81.504 | 79.141 | 145 | 1,033 |
| Diagonal only | 81.343 | 79.073 | 143 | 1,017 |
| Random basis | 81.355 | 79.069 | 140 | 1,029 |
| Rotate text basis | 81.419 | 79.179 | 147 | 1,042 |
| Matched with weight .01 | 81.464 | 79.109 | 144 | 1,020 |

The matched setting at .05 trails both broken correspondence controls on both retrieval metrics. Fewer very low precision queries coexist with more zero-hit queries. The experiment offers no clear reason to attribute gains to the correct gallery covariance. This is a single-seed screen. All 103 tests passed. [Training log](results/kd_32cov.json), [raw-image replay](results/kd_covcheck32_replay.json), [implementation](src/redraw_cov.py).

## Does the object name change which shape details transfer?

[ARO](https://arxiv.org/abs/2210.01936) finds that good retrieval can coexist with incorrect object-attribute binding. We used both frozen text encoders to express 32 pairs of opposing shape terms in each of 104 training nouns for photos and sketches. Subtracting the mean over nouns isolates a noun-dependent component. For each shape contrast, take the inner product of a drawing and a gallery image over those nouns. Match the resulting shape-by-gallery array between student and teacher. This uses generic text probes during training only. We do not have human annotations verifying whether each attribute is actually present.

| Method | Mean mAP@200 | Mean P@200 |
|---|---:|---:|
| Noun-dependent | 80.773 | 78.420 |
| Permute nouns on photo side | 80.704 | 78.444 |
| Permute shape axis | 80.677 | 78.471 |
| Permute gallery | 80.631 | 78.383 |
| Mean over nouns only | 80.822 | 78.476 |
| Keep both components | 80.723 | 78.501 |
| Noun-dependent at three times the weight | 80.710 | 78.325 |

Generic shape contrasts beat the noun-dependent model in the mean. Increasing its weight improved window and hurt door precision against signed order switches at every seed. This motivates testing generic cues directly. [Code](src/shape_binding.py), [seed 42](results/kd_bindcheck32_replay.json), [seeds 137 and 271](results/kd_nouncheck32_replay.json).

## What survives in a drawing of a particular photograph?

Consider two photos from the same category. Compare shape agreement between a sketch and its actual source against agreement with a different source. Each of 32 text contrasts has three evidence levels in each modality. Weak evidence is an empirical bin, not an annotation that a human left out the feature. Compare the two 3 by 3 frequency tables using `H = log((paired + 2) / (permuted + 2))` elementwise, then use `(H + H^T) / 2`. The paired and permuted samples share both marginals. Extra source identifiers from filenames are required for 57,585 eligible training sketches. We split 104 training classes into four folds. The thresholds and H for a query exclude its class fold. Text directions average all 104 training nouns. No held-out evaluation category enters these tables.

The teacher returns a score for each shape contrast and gallery photo using discrete states. The student uses differentiable states with batch standardization. Match centered arrays by cosine using separate gradients for sketch and photo, with weights .05 and .25 inside modality KD. The original AP-based text KD and domain KL remain active. No extra computation at retrieval. A training-fold diagnostic asks which of two same-class photos was the source. Mean accuracy was 61.70% for the symmetric table, 60.33% for a fixed linear table and 66.61% for teacher cosine. This diagnostic measures source matching, distinct from category retrieval.

| mAP@200 / P@200 | Seed 42 | Seed 137 | Seed 271 | Mean |
|---|---:|---:|---:|---:|
| AP control | 81.376 / 79.066 | 80.360 / 78.013 | 80.203 / 78.126 | 80.646 / 78.401 |
| Earlier refroll | 81.575 / 79.269 | 80.737 / 78.450 | 80.710 / 78.405 | 81.007 / 78.708 |
| Symmetric | 81.699 / 79.397 | 80.299 / 77.975 | 80.897 / 78.633 | 80.965 / 78.668 |
| Directed | 81.546 / 79.255 | 79.992 / 77.650 | 80.543 / 78.293 | 80.694 / 78.399 |
| Fixed linear | 81.557 / 79.228 | 80.310 / 77.964 | 80.546 / 78.265 | 80.804 / 78.486 |
| Permute gallery with symmetric table | 81.540 / 79.226 | 80.453 / 78.143 | 80.599 / 78.419 | 80.864 / 78.596 |

All three symmetric runs outscore the directed variant, but the margin over permuting the gallery is 0.101 mAP and 0.072 P on average, reversing at seed 137. The same seed shows a loss to the AP control. Initial parameters and per-epoch sample ordering match within each seed for the new cue, binding and order-switch experiments. The best epochs among the two evaluated were 2, 2 and 1 for seeds 42, 137 and 271. There is no evidence here about recovery after epoch 2. A fixed method evaluated on new test data is needed to separate generalization from repeated selection.

At seed 42, `cuesym2` improves on `swdir2` by 0.119 mAP and 0.097 P, reducing zero-hit queries from 147 to 139 and queries below .20 precision from 1,005 to 993. Window P improves 2.552 points while door loses 2.616 and saw loses 3.059. The number of door results retrieved for window sketches decreases by 2,645, but the reverse confusion increases by 3,486. The combined pair therefore has 841 more incorrect retrievals. A gain on one class can reflect a change in preference between labels without better separation.

A useful next test is to compare two different photos of the same class with an otherwise identical set of distractors and ask which changes in local evidence consistently track which source was drawn. Use both directions of each confusion pair, shuffled-source controls and fixed seeds before interpreting a score gain. The original domain KL remains fixed. [Code](src/cue_channel.py), [training diagnostics](results/kd_32cue.json), [first replay](results/kd_cuecheck32_replay.json), [replication](results/kd_tracecheck32_replay.json). All 109 tests passed on Colab.

## Do difficult alternatives or missing class names help?

We ran 57 additional Colab G4 trials on the original images. For each training pair i the photo is sampled from the sketch category. The two-way score compares the sum for assignments (i,i) and (j,j) against (i,j) and (j,i). For each sketch, the eight other-class candidates with the smallest teacher assignment gaps form the hard set. The student matches a vector of contributions to this gap from the 32 cue tables. Any additive bias specific to one photo or one sketch cancels. A one-way control keeps the same competitors but compares only the two scores for sketch i.

The second study uses products of centered differences in each sketch and photo pair's CLIP text scores. Hiding removes the two corresponding category names from this auxiliary term only. The placebo removes two shifted names. The AP and alternative text terms still have the complete seen vocabulary. Both studies retain the original domain KD.

| Three-seed mean | mAP@200 | P@200 | Window and door errors | Saw and sword errors |
|---|---:|---:|---:|---:|
| Original symmetric cues | 80.965 | 78.668 | 78,567 | 45,369 |
| Two-way hard | 80.876 | 78.583 | 78,612 | 47,403 |
| Two-way cyclic | 80.552 | 78.333 | 81,359 | 42,898 |
| Two-way shuffled cues | 80.730 | 78.469 | 77,561 | 47,593 |
| One-way hard | 80.821 | 78.607 | 77,683 | 44,990 |
| Hide both names, .05 | 80.718 | 78.513 | 76,487 | 44,567 |
| Full vocabulary, .05 | 80.704 | 78.472 | 78,584 | 44,649 |
| Shifted mask, .05 | 80.799 | 78.571 | 76,564 | 44,460 |
| Hide both names, .015 | 80.714 | 78.425 | 76,844 | 44,469 |
| Full vocabulary, .015 | 80.720 | 78.492 | 77,677 | 43,879 |
| Shifted mask, .015 | 80.796 | 78.522 | 77,358 | 44,345 |
| Shifted teacher scores, .015 | 80.599 | 78.409 | 78,441 | 43,223 |

Each count is the mean number of incorrect gallery slots across both query directions in the top 200. Hashes for prompt initialization, sketch order and sampled photos matched for each seed. The hard set helps against cyclic selection at all three seeds, but the two-way loss underperforms the original cue method and increases saw and sword confusions at every seed. The shifted mask beats hiding the correct names in both mean metrics at each weight. These are negative results for both proposed mechanisms.

Sixteen single-factor changes to `cuesym` at seed 42 tested learning rate, cue loss strength, photo gradient ratio and each text temperature. No change improved the joint score. The closest, photo temperature .12, scored 81.695 / 79.352 against 81.699 / 79.397. Across the 57 trials we evaluated two epochs and replayed the better joint checkpoint from raw images. All 113 tests passed in the final Colab job. None of the trials establish what happens beyond the second epoch.

Sources for this comparison include the [two-way objective](src/duel.py), [masked vocabulary objective](src/implicit.py), [competitor replay](results/kd_duelcheck32_replay.json), [additional seeds](results/kd_rivalcheck32_replay.json), [masked vocabulary replay](results/kd_hiddencheck32_replay.json), [paired controls](results/kd_vocabcheck32_replay.json) and [sensitivity replay](results/kd_probecheck32_replay.json).

## Does an early drop justify stopping mid-epoch?

The same ten evaluations per run on the 21 unseen categories yielded the following results. Each cell contains mAP@200 / P@200 and the cumulative optimizer update. An epoch contains 899 updates. The final digit of each checkpoint name identifies its epoch. Read `selected_update` in the log for the exact step.

| Objective | Seed 42 | Seed 137 | Seed 271 | Mean |
|---|---:|---:|---:|---:|
| AP | 81.376 / 79.066 at 1798 | 80.525 / 78.149 at 1124 | 80.644 / 78.558 at 1574 | 80.848 / 78.591 |
| Symmetric cues | 81.699 / 79.397 at 1798 | 80.707 / 78.353 at 1574 | 80.897 / 78.633 at 899 | 81.101 / 78.794 |

With this equal evaluation budget, symmetric cues improved both metrics over AP in all three runs. All twelve epoch endpoints exactly reproduced the earlier logs. Selecting a snapshot for replay leaves the live optimizer parameters intact for the next epoch. Seed 42 cue precision fell from 78.613 at update 450 to 77.908 at 675 and reached 79.397 at 1798. Stopping at the first within-epoch dip would lose this recovery. This experiment does not establish recovery after epoch two. [Training curves](results/kd_32peak.json) and [replay](results/kd_peakcheck32_replay.json).

## Which queries put an image in the top 200?

For each of 72,945 training photos, count the classes of sketches retrieving it at ranks 1 to 200 and 201 to 400. Compare differences in these smoothed profiles for two same-class photos with differences in their student sketch-text scores. The symmetric cue loss remains active. Only 1,136 photos never appear in the first 200.

| Two epoch endpoints, three seeds | mAP@200 | P@200 |
|---|---:|---:|
| cuesym | 80.965 | 78.668 |
| ibboundary | 80.831 | 78.609 |
| ibhits | 80.808 | 78.543 |
| iboutside | 80.857 | 78.556 |
| ibpermute | 80.914 | 78.617 |

The within-class permutation wins at seed 42. Its success weakens the case for a photo-specific target. It adds four zero-hit queries and two queries below .20 precision compared with cuesym2. [Replay](results/kd_inboundcheck32_replay.json) and [replication](results/kd_repeatcheck32_replay.json). All 116 tests passed on G4.
