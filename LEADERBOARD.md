# Verified Sketchy-Ext-2 checkpoints

Each row reports both metrics for one ViT-B/32 from a raw-image replay on Colab. We tuned and selected on the 21 unseen classes. The ranking maximizes the smaller signed distance to the two targets in percentage points, breaking ties by mAP. Positive or zero values meet both targets.

The epoch is the last digit of the checkpoint name. Open the configuration and use the name without that digit as the key. Each report contains the full SHA-256, per-class diagnostics and confusion counts. The last column abbreviates the digest.

| Checkpoint | mAP@200 | P@200 | Joint margin | Zero hits | Tokens | Configuration | SHA-256 prefix |
|---|---:|---:|---:|---:|---:|---|---|
| [ident3](results/ident_replay.json) | 81.302 | 79.040 | -0.960 | 152 | 3 | [kd_ident32](configs/kd_ident32.json) | `f0211fb65a3e` |
| [twopool2](results/kd_twocheck32_replay.json) | 81.391 | 78.970 | -1.030 | 138 | 2 | [kd_32two](configs/kd_32two.json) | `d9a98684e7fa` |
| [colkd2](results/kd_columnscheck32_replay.json) | 81.294 | 78.949 | -1.051 | 151 | 2 | [kd_32columns](configs/kd_32columns.json) | `771fce6365ef` |
| [meanres2](results/kd_withincheck32_replay.json) | 81.134 | 78.910 | -1.090 | 153 | 2 | [kd_32within](configs/kd_32within.json) | `e16184be5d4a` |
| [halfres2](results/kd_withincheck32_replay.json) | 81.200 | 78.873 | -1.127 | 140 | 2 | [kd_32within](configs/kd_32within.json) | `51b8297834e4` |
| [two2](results/kd_twocheck32_replay.json) | 81.149 | 78.873 | -1.127 | 147 | 2 | [kd_32two](configs/kd_32two.json) | `51d75077c809` |
| [unpaired2](results/kd_columnscheck32_replay.json) | 81.121 | 78.830 | -1.170 | 156 | 2 | [kd_32columns](configs/kd_32columns.json) | `202074a8f262` |
| [ownres2](results/kd_withincheck32_replay.json) | 81.099 | 78.802 | -1.198 | 137 | 2 | [kd_32within](configs/kd_32within.json) | `c383d17720a4` |
| [feedend2](results/kd_feedbackcheck32_replay.json) | 80.932 | 78.764 | -1.236 | 143 | 3 | [kd_32feedback](configs/kd_32feedback.json) | `d4ac055f0774` |
| [nearest3](results/kd_neighborcheck32_replay.json) | 80.923 | 78.758 | -1.242 | 159 | 3 | [kd_32neighbor](configs/kd_32neighbor.json) | `07567c541238` |
| [firmer2](results/kd_intensitycheck32_replay.json) | 80.919 | 78.724 | -1.276 | 155 | 3 | [kd_32intensity](configs/kd_32intensity.json) | `523050bb7eea` |
| [alignsk3](results/kd_aligncheck32_replay.json) | 80.926 | 78.710 | -1.290 | 152 | 3 | [kd_32align](configs/kd_32align.json) | `6c86c3c33e34` |
| [uniform3](results/kd_neighborcheck32_replay.json) | 80.952 | 78.690 | -1.310 | 163 | 3 | [kd_32neighbor](configs/kd_32neighbor.json) | `6e2b8a3dabf5` |
| [smallpool3](results/kd_ratecheck32_replay.json) | 80.962 | 78.681 | -1.319 | 144 | 3 | [kd_32rate](configs/kd_32rate.json) | `a8f95ab8fdc5` |
| [mass3](results/kd_gallerycheck32_replay.json) | 80.906 | 78.650 | -1.350 | 162 | 3 | [kd_32gallery](configs/kd_32gallery.json) | `bf681c9e162d` |
| [photomid2](results/kd_branchcheck32_replay.json) | 80.862 | 78.624 | -1.376 | 143 | 2 | [kd_32branch](configs/kd_32branch.json) | `e8da0ff59c48` |
| [once3](results/kd_routes32_replay.json) | 80.920 | 78.620 | -1.380 | 176 | 3 | [kd_32route](configs/kd_32route.json) | `f4b403f732fe` |
| [photoref2](results/kd_branchcheck32_replay.json) | 80.800 | 78.617 | -1.383 | 124 | 2 | [kd_32branch](configs/kd_32branch.json) | `b800ced0e153` |
| [dualkd2](results/kd_columnscheck32_replay.json) | 80.842 | 78.590 | -1.410 | 143 | 2 | [kd_32columns](configs/kd_32columns.json) | `fa8095723e65` |
| [slowphpool2](results/kd_splitcheck32_replay.json) | 80.610 | 78.549 | -1.451 | 163 | 3 | [kd_32split](configs/kd_32split.json) | `fd1c52657084` |
| [alignpool3](results/kd_aligncheck32_replay.json) | 80.875 | 78.538 | -1.462 | 163 | 3 | [kd_32align](configs/kd_32align.json) | `a45148b6c1ca` |
| [neigh3](results/kd_neighborcheck32_replay.json) | 80.748 | 78.534 | -1.466 | 175 | 3 | [kd_32neighbor](configs/kd_32neighbor.json) | `c3d88fd86f56` |
| [slowskpool2](results/kd_splitcheck32_replay.json) | 80.745 | 78.523 | -1.477 | 141 | 3 | [kd_32split](configs/kd_32split.json) | `ca13975bd478` |
| [cooler2](results/kd_intensitycheck32_replay.json) | 80.637 | 78.513 | -1.487 | 170 | 3 | [kd_32intensity](configs/kd_32intensity.json) | `a001ba005eb5` |
| [regular2](results/kd_intensitycheck32_replay.json) | 80.538 | 78.496 | -1.504 | 149 | 3 | [kd_32intensity](configs/kd_32intensity.json) | `f1fdf58e89f8` |
| [rankpool2](results/kd_more32_replay.json) | 80.651 | 78.467 | -1.533 | 156 | 3 | [kd_32rank](configs/kd_32rank.json) | `761bcdbfd530` |
| [rank2](results/kd_more32_replay.json) | 80.617 | 78.434 | -1.566 | 147 | 3 | [kd_32rank](configs/kd_32rank.json) | `2cbf71e496c1` |
| [small2](results/kd_ratecheck32_replay.json) | 80.454 | 78.428 | -1.572 | 144 | 3 | [kd_32rate](configs/kd_32rate.json) | `3ca0fe9f6207` |
| [tiedall2](results/kd_tiedcheck32_replay.json) | 80.439 | 78.408 | -1.592 | 151 | 2 | [kd_32tied](configs/kd_32tied.json) | `00748e546ef0` |
| [region2](results/kd_patchcheck32_replay.json) | 80.488 | 78.403 | -1.597 | 143 | 3 | [kd_32patch](configs/kd_32patch.json) | `7d0d794c13d1` |
| [reference2](results/kd_intensitycheck32_replay.json) | 80.472 | 78.379 | -1.621 | 128 | 3 | [kd_32intensity](configs/kd_32intensity.json) | `cf793e0644be` |
| [nine2](results/kd_tune32_replay.json) | 80.632 | 78.345 | -1.655 | 144 | 9 | [kd_32nine](configs/kd_32nine.json) | `a2c7bae88627` |
| [softteach2](results/kd_tune32_replay.json) | 80.435 | 78.325 | -1.675 | 158 | 3 | [kd_32temp](configs/kd_32temp.json) | `dec3a5b760a5` |
| [sharpteach3](results/kd_tune32_replay.json) | 80.417 | 78.322 | -1.678 | 166 | 3 | [kd_32temp](configs/kd_32temp.json) | `a02a5b2fde01` |
| [route2](results/kd_routes32_replay.json) | 80.395 | 78.320 | -1.680 | 175 | 3 | [kd_32route](configs/kd_32route.json) | `8a519fb50771` |
| [full2](results/kd_tune32_replay.json) | 80.314 | 78.325 | -1.686 | 129 | 3 | [kd_32span](configs/kd_32span.json) | `9436275f0c1a` |
| [regionpool2](results/kd_patchcheck32_replay.json) | 80.515 | 78.310 | -1.690 | 158 | 3 | [kd_32patch](configs/kd_32patch.json) | `ca5a7d86d374` |
| [weight3](results/kd_routes32_replay.json) | 80.387 | 78.300 | -1.700 | 133 | 3 | [kd_32route](configs/kd_32route.json) | `2af4a4530337` |
| [preserve3](results/kd_gallerycheck32_replay.json) | 80.410 | 78.269 | -1.731 | 156 | 3 | [kd_32gallery](configs/kd_32gallery.json) | `20745bb4bbc7` |
| [gallerypool3](results/kd_gallerycheck32_replay.json) | 80.478 | 78.260 | -1.740 | 160 | 3 | [kd_32gallery](configs/kd_32gallery.json) | `6730c529138b` |
| [align3](results/kd_aligncheck32_replay.json) | 80.274 | 78.246 | -1.754 | 127 | 3 | [kd_32align](configs/kd_32align.json) | `e4685b5daf01` |
| [adam2](results/kd_adamcheck32_replay.json) | 80.288 | 78.232 | -1.768 | 141 | 3 | [kd_32adam](configs/kd_32adam.json) | `e06064afdca4` |
| [finepool1](results/kd_adamcheck32_replay.json) | 80.319 | 78.229 | -1.771 | 132 | 3 | [kd_32adam](configs/kd_32adam.json) | `a31fac9e9407` |
| [sketchsoft2](results/kd_branchcheck32_replay.json) | 80.452 | 78.222 | -1.778 | 136 | 2 | [kd_32branch](configs/kd_32branch.json) | `f3c6305d0d59` |
| [lowercm2](results/kd_tune32_replay.json) | 80.326 | 78.217 | -1.783 | 144 | 3 | [kd_32temp](configs/kd_32temp.json) | `5b3bb5b99744` |
| [onepool2](results/kd_more32_replay.json) | 80.463 | 78.213 | -1.787 | 157 | 1 | [kd_32one](configs/kd_32one.json) | `177ac97abd01` |
| [adampool2](results/kd_adamcheck32_replay.json) | 80.329 | 78.185 | -1.815 | 162 | 3 | [kd_32adam](configs/kd_32adam.json) | `5c6c505733ba` |
| [slowsk2](results/kd_splitcheck32_replay.json) | 80.185 | 78.211 | -1.815 | 149 | 3 | [kd_32split](configs/kd_32split.json) | `ad821e2a315b` |
| [gallery2](results/kd_gallerycheck32_replay.json) | 80.238 | 78.184 | -1.816 | 144 | 3 | [kd_32gallery](configs/kd_32gallery.json) | `68ce4b9d8ad7` |
| [local2](results/kd_routes32_replay.json) | 80.103 | 78.118 | -1.897 | 158 | 3 | [kd_32route](configs/kd_32route.json) | `0e4c947366b0` |
| [mean2](results/kd_exchangecheck32_replay.json) | 80.266 | 78.101 | -1.899 | 160 | 3 | [kd_32exchange](configs/kd_32exchange.json) | `da535ab8816b` |
| [feedmid2](results/kd_feedbackcheck32_replay.json) | 80.323 | 78.097 | -1.903 | 140 | 3 | [kd_32feedback](configs/kd_32feedback.json) | `ce8928cae8c8` |
| [fine1](results/kd_adamcheck32_replay.json) | 80.217 | 78.093 | -1.907 | 119 | 3 | [kd_32adam](configs/kd_32adam.json) | `df0dc28dc345` |
| [fourpool3](results/kd_fourcheck32_replay.json) | 80.354 | 78.065 | -1.935 | 171 | 4 | [kd_32four](configs/kd_32four.json) | `f815e5f8fd1d` |
| [read3](results/kd_carrycheck32_replay.json) | 80.420 | 78.044 | -1.956 | 146 | 3 | [kd_32carry](configs/kd_32carry.json) | `50da0d880014` |
| [four2](results/kd_fourcheck32_replay.json) | 80.162 | 77.990 | -2.010 | 143 | 4 | [kd_32four](configs/kd_32four.json) | `6289fd09a617` |
| [tinypool2](results/kd_ratecheck32_replay.json) | 80.050 | 77.963 | -2.037 | 143 | 3 | [kd_32rate](configs/kd_32rate.json) | `917930ac0e99` |
| [tiny2](results/kd_ratecheck32_replay.json) | 80.074 | 77.946 | -2.054 | 128 | 3 | [kd_32rate](configs/kd_32rate.json) | `41467495d95a` |
| [resp1](results/kd_carrycheck32_replay.json) | 80.058 | 77.945 | -2.055 | 114 | 3 | [kd_32carry](configs/kd_32carry.json) | `ea644253ecd7` |
| [classmap3](results/kd_patchcheck32_replay.json) | 80.232 | 77.939 | -2.061 | 169 | 3 | [kd_32patch](configs/kd_32patch.json) | `a8e4a22c96be` |
| [one3](results/kd_more32_replay.json) | 80.261 | 77.894 | -2.106 | 151 | 1 | [kd_32one](configs/kd_32one.json) | `f59003e8cf04` |
| [ground2](results/kd_more32_replay.json) | 79.929 | 77.883 | -2.117 | 123 | 3 | [kd_32ground](configs/kd_32ground.json) | `a86e4c33c5d5` |
| [center2](results/kd_exchangecheck32_replay.json) | 80.294 | 77.877 | -2.123 | 151 | 3 | [kd_32exchange](configs/kd_32exchange.json) | `c9fcb87fd93c` |
| [guide1](results/kd_carrycheck32_replay.json) | 80.187 | 77.871 | -2.129 | 116 | 3 | [kd_32carry](configs/kd_32carry.json) | `17f5327428e6` |
| [slowph3](results/kd_splitcheck32_replay.json) | 80.028 | 77.855 | -2.145 | 153 | 3 | [kd_32split](configs/kd_32split.json) | `9be7d0424a45` |
| [photoequal3](results/kd_branchcheck32_replay.json) | 79.971 | 77.759 | -2.241 | 135 | 2 | [kd_32branch](configs/kd_32branch.json) | `551080619185` |
| [blend2](results/kd_more32_replay.json) | 79.894 | 77.730 | -2.270 | 150 | 3 | [kd_32ground](configs/kd_32ground.json) | `4d4c4e75dc11` |
| [shapepool3](results/kd_shapecheck32_replay.json) | 80.108 | 77.717 | -2.283 | 167 | 3 | [kd_32shape](configs/kd_32shape.json) | `e2c446b6244b` |
| [span2](results/kd_tune32_replay.json) | 79.737 | 77.655 | -2.345 | 124 | 3 | [kd_32span](configs/kd_32span.json) | `f49ab6951c0f` |
| [shape2](results/kd_shapecheck32_replay.json) | 79.886 | 77.640 | -2.360 | 139 | 3 | [kd_32shape](configs/kd_32shape.json) | `3f82443e85f0` |
| [shared2](results/kd_shapecheck32_replay.json) | 79.842 | 77.629 | -2.371 | 156 | 3 | [kd_32shape](configs/kd_32shape.json) | `048766099d95` |
| [spanpool2](results/kd_tune32_replay.json) | 79.628 | 77.640 | -2.372 | 127 | 3 | [kd_32span](configs/kd_32span.json) | `a452adfa6a21` |
| [tiedpool2](results/kd_tiedcheck32_replay.json) | 79.704 | 77.613 | -2.387 | 148 | 2 | [kd_32tied](configs/kd_32tied.json) | `1befb5f51ca1` |
| [ninepool2](results/kd_tune32_replay.json) | 79.825 | 77.568 | -2.432 | 160 | 9 | [kd_32nine](configs/kd_32nine.json) | `7c9b6ecfb398` |
| [swap1](results/kd_exchangecheck32_replay.json) | 79.734 | 77.507 | -2.493 | 138 | 3 | [kd_32exchange](configs/kd_32exchange.json) | `41de3649274b` |
| [onlymid1](results/kd_feedbackcheck32_replay.json) | 79.598 | 77.357 | -2.643 | 126 | 3 | [kd_32feedback](configs/kd_32feedback.json) | `2144e4e23636` |
| [tiedref2](results/kd_tiedcheck32_replay.json) | 79.222 | 77.097 | -2.903 | 131 | 2 | [kd_32tied](configs/kd_32tied.json) | `cc0efeb35232` |
