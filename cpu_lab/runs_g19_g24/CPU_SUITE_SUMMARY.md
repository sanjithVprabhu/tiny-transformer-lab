# GPU suite summary

## G2: data mixing on seven skills

Not run yet.

## G4: complex multiplication on cyclic tasks

Not run yet.

## G5: fully complex transformer vs parameter-matched real

Not run yet.

## G6: parametrising the complex embedding

Not run yet.

## G7: conditions from complex numbers (conjugate tying, half-spectrum, phase-only weights)

Not run yet.

## G8: cheap-arithmetic weights (shift / swap instead of multiply)

Not run yet.

## G10: cheap weights on real text (bits per byte, lower is better)

Not run yet.

## G11: loss-surface shape

Not run yet.

## G12: physics / wave-function constraints (steps to 99%, a + b mod p)

| p | Output penalty | Arm | Steps per seed | Median |
| --- | --- | --- | --- | --- |
| 59 | 0.0 | R+pot_pen0.0_p59 | [3700, 3800] | 3750 |
| 59 | 0.0 | R+tern_pen0.0_p59 | [5500, 2800] | 4150 |
| 59 | 0.0 | R_pen0.0_p59 | [3300, 4900, 3400] | 3400 |
| 59 | 0.0 | R_pen0.0_p59_d4 | [None, None] | 8000 |
| 59 | 0.0 | R_pen0.0_p59_d6 | [4000, 3000] | 3500 |
| 59 | 0.0 | adaptive-c0.7p2+sph_pen0.0_p59 | [800, 600, 600] | 600 |
| 59 | 0.0 | adaptive-c0.7p2-both-m3+sph_pen0.0_p59 | [1000, 700] | 850 |
| 59 | 0.0 | adaptive-c0.7p2-grad_pen0.0_p59 | [1200, 1300] | 1250 |
| 59 | 0.0 | adaptive-c0.7p2-m3+pot_pen0.0_p59 | [1200, 1300] | 1250 |
| 59 | 0.0 | adaptive-c0.7p2-m3_pen0.0_p59 | [1200, 1400] | 1300 |
| 59 | 0.0 | adaptive-c0.7p2_pen0.0_p59 | [1200, 1400, 1200] | 1200 |
| 59 | 0.0 | adaptive-c0.9p3_pen0.0_p59 | [2300, 2600, 2200] | 2300 |
| 59 | 0.0 | collapse100+sph+pot_pen0.0_p59 | [600, 500] | 550 |
| 59 | 0.0 | collapse100+sph+tern_pen0.0_p59 | [1700, 5000] | 3350 |
| 59 | 0.0 | collapse100+sph_pen0.0_p59 | [400, 400] | 400 |
| 59 | 0.0 | collapse100grad_pen0.0_p59 | [600, 700] | 650 |
| 59 | 0.0 | collapse50grad_pen0.0_p59 | [500, 500] | 500 |
| 59 | 0.0 | ring-L1+pot_pen0.0_p59 | [1300, 1300] | 1300 |
| 59 | 0.0 | ring-L1_pen0.0_p59_d4 | [None, None] | 8000 |
| 59 | 0.0 | ring-L1_pen0.0_p59_d6 | [None, None] | 8000 |
| 59 | 0.0 | sphere_pen0.0_p59 | [1000, 600] | 800 |
| 59 | 0.0 | tunerJ4-ex0.1_pen0.0_p59_d8 | [None, None, 7300, 7100, 1700] | 7300 |
| 59 | 0.0 | tunerJ4_pen0.0_p59_d4 | [None, None] | 8000 |
| 59 | 0.0 | tunerJ4_pen0.0_p59_d6 | [None, 7900] | 7950 |
| 59 | 0.0 | tunerJ4_pen0.0_p59_d8 | [None, None, 2400, 1800, 900] | 2400 |
| 59 | 0.0 | tunerJ8+pot_pen0.0_p59 | [1600, 1100, None, None, 1500] | 1600 |
| 59 | 0.0 | tunerJ8+sph_pen0.0_p59 | [3100, 1200, 600, 1100, 400] | 1100 |
| 59 | 0.0 | tunerJ8-frozen_pen0.0_p59 | [1400, None] | 4700 |
| 59 | 0.0 | tunerJ8_pen0.0_p59 | [300, 2100] | 1200 |
| 97 | 0.0 | R+pot_pen0.0_p97 | [1800] | 1800 |
| 97 | 0.0 | R+tern_pen0.0_p97 | [1900] | 1900 |
| 97 | 0.0 | R_pen0.0_p97 | [1600, 1300] | 1450 |
| 97 | 0.0 | adaptive-c0.7p2+sph_pen0.0_p97 | [500, 500] | 500 |
| 97 | 0.0 | adaptive-c0.7p2-both-m3+sph_pen0.0_p97 | [800] | 800 |
| 97 | 0.0 | adaptive-c0.7p2-grad_pen0.0_p97 | [900] | 900 |
| 97 | 0.0 | adaptive-c0.7p2-m3+pot_pen0.0_p97 | [900] | 900 |
| 97 | 0.0 | adaptive-c0.7p2-m3_pen0.0_p97 | [900] | 900 |
| 97 | 0.0 | adaptive-c0.7p2_pen0.0_p97 | [900, 800, 1100] | 900 |
| 97 | 0.0 | collapse100+sph+pot_pen0.0_p97 | [300] | 300 |
| 97 | 0.0 | collapse100+sph+tern_pen0.0_p97 | [1000] | 1000 |
| 97 | 0.0 | collapse100+sph_pen0.0_p97 | [400] | 400 |
| 97 | 0.0 | collapse100grad_pen0.0_p97 | [500] | 500 |
| 97 | 0.0 | collapse50grad_pen0.0_p97 | [400] | 400 |
| 97 | 0.0 | ring-L1+pot_pen0.0_p97 | [1300] | 1300 |
| 97 | 0.0 | sphere_pen0.0_p97 | [2000] | 2000 |
| 97 | 0.0 | tunerJ4-ex0.1_pen0.0_p97_d8 | [None, None, None, 3800, None] | 8000 |
| 97 | 0.0 | tunerJ4-ex1_pen0.0_p97_d8 | [None, None] | 8000 |
| 97 | 0.0 | tunerJ4_pen0.0_p97_d8 | [None, None, None, None, 900] | 8000 |
| 97 | 0.0 | tunerJ8+pot_pen0.0_p97 | [500, 700, 700, 2400, 700] | 700 |
| 97 | 0.0 | tunerJ8+sph_pen0.0_p97 | [400, 400, 600, 900, 400] | 400 |
| 97 | 0.0 | tunerJ8-frozen_pen0.0_p97 | [700] | 700 |
| 97 | 0.0 | tunerJ8_pen0.0_p97 | [200] | 200 |

Read: each arm against R at the same p and penalty. Kill: a constraint is worth keeping if it beats R on most seeds; box-L1 against ring-L1 tests whether the boundary condition must match the task.

## G13: wave priors on the transformer's digit embeddings (steps to 95% / 99%)

Not run yet.

## G20: across modalities (text first: bits per byte, lower is better; others: test accuracy)

| Modality | Arm | Data | Final per seed | Steps to reach base's final (per seed) |
| --- | --- | --- | --- | --- |
| text | base | {'text': 'prose+code+maths'} | [2.805] | [2000] |
| text | sphere | {'text': 'prose+code+maths'} | [2.275] | [750] |
| text | adaptive | {'text': 'prose+code+maths'} | [2.831] | [None] |
| text | pot | {'text': 'prose+code+maths'} | [2.788] | [2000] |
| image | base | {'image': 'shapes'} | [0.948] | [1750] |
| image | sphere | {'image': 'shapes'} | [0.925] | [None] |
| image | adaptive | {'image': 'shapes'} | [0.949] | [1250] |
| image | pot | {'image': 'shapes'} | [0.968] | [1500] |
| video | base | {'video': 'blobs'} | [1.0] | [250] |
| video | sphere | {'video': 'blobs'} | [1.0] | [250] |
| video | adaptive | {'video': 'blobs'} | [1.0] | [250] |
| video | pot | {'video': 'blobs'} | [1.0] | [250] |
| audio | base | {'audio': 'sounds'} | [1.0] | [250] |
| audio | sphere | {'audio': 'sounds'} | [1.0] | [250] |
| audio | adaptive | {'audio': 'sounds'} | [1.0] | [250] |
| audio | pot | {'audio': 'sounds'} | [1.0] | [250] |
| omni | base | {'image': 'shapes', 'video': 'blobs', 'audio': 'sounds'} | [0.983] | [2000] |
| omni | sphere | {'image': 'shapes', 'video': 'blobs', 'audio': 'sounds'} | [0.964] | [None] |
| omni | adaptive | {'image': 'shapes', 'video': 'blobs', 'audio': 'sounds'} | [0.985] | [2000] |
| omni | pot | {'image': 'shapes', 'video': 'blobs', 'audio': 'sounds'} | [0.971] | [None] |

Read: the same arms on every modality. An arm generalises if it reaches base's final value sooner on most seeds in most modalities. Position-embedding geometry: results/g19_own/G19_MULTIMODAL_GEOMETRY.md; pretrained models: results/G19_MULTIMODAL_GEOMETRY.md.

## G15: collapse onto a few waves, width, phase grids

| Collapse arm (step, which waves) | Steps to 99% per seed |
| --- | --- |
| adaptive-c0.7p2 p59 | [1200, 1200, 1400] |
| adaptive-c0.7p2 p97 | [800, 900, 1100] |
| adaptive-c0.7p2+sph p59 | [600, 600, 800] |
| adaptive-c0.7p2+sph p97 | [500, 500] |
| adaptive-c0.7p2-both-m3+sph p59 | [700, 1000] |
| adaptive-c0.7p2-both-m3+sph p97 | [800] |
| adaptive-c0.7p2-grad p59 | [1200, 1300] |
| adaptive-c0.7p2-grad p97 | [900] |
| adaptive-c0.7p2-m3 p59 | [1200, 1400] |
| adaptive-c0.7p2-m3 p97 | [900] |
| adaptive-c0.7p2-m3+pot p59 | [1200, 1300] |
| adaptive-c0.7p2-m3+pot p97 | [900] |
| adaptive-c0.9p3 p59 | [2200, 2300, 2600] |
| collapse100+sph p59 | [400, 400] |
| collapse100+sph p97 | [400] |
| collapse100+sph+pot p59 | [500, 600] |
| collapse100+sph+pot p97 | [300] |
| collapse100+sph+tern p59 | [1700, 5000] |
| collapse100+sph+tern p97 | [1000] |
| collapse100grad p59 | [600, 700] |
| collapse100grad p97 | [500] |
| collapse50grad p59 | [500, 500] |
| collapse50grad p97 | [400] |

| Width arm | d | Steps to 99% per seed | Final accuracy |
| --- | --- | --- | --- |
| R | 4 | [None, None] | [0.45, 0.61] |
| R | 6 | [3000, 4000] | [1.0, 0.99] |
| ring-L1 | 4 | [None, None] | [0.62, 0.7] |
| ring-L1 | 6 | [None, None] | [0.91, 0.83] |
| tunerJ4 | 4 | [None, None] | [0.98, 0.98] |
| tunerJ4 | 6 | [None, 7900] | [0.61, 0.99] |
| tunerJ4 | 8 | [None, 900, None, None, 2400, None, 900, None, None, 1800] | [0.79, 1.0, 0.74, 0.46, 1.0, 0.94, 1.0, 0.98, 0.86, 0.74] |
| tunerJ4-ex0.1 | 8 | [None, 7300, None, 7100, None, None, None, 3800, 1700, None] | [0.56, 0.99, 0.98, 1.0, 0.46, 0.86, 0.44, 0.8, 1.0, 0.87] |
| tunerJ4-ex1 | 8 | [None, None] | [0.44, 0.46] |

Phase-grid (PSK) arms are in the G8 table (C-psk8, C-conj-psk16, ...). Wave probes: results/quantum_probe.json.

## G17: number tokens as waves (helix) vs pre-trained GPT-2 embeddings vs from scratch

| d | Arm | To 95% per seed | To 99% per seed | Final accuracy |
| --- | --- | --- | --- | --- |
| 128 | adaptive-c0.7p2 | [None] | [None] | [0.0073] |
| 128 | adaptive-c0.9p3 | [8000] | [None] | [0.9552] |
| 128 | adaptive-c0.9p3-fourier | [7750] | [None] | [0.8065] |
| 128 | adaptive-c0.9p3-fourier-grad | [None] | [None] | [0.7563] |
| 128 | tunerJ16 | [250, 750, 2000] | [250, 750, 2000] | [0.9611, 1.0, 0.9999] |
|  | dials, seed 0 | start [6.04, 6.3, 6.33, 7.3, 9.86, 14.76, 15.26, 21.28, 23.78, 39.2, 42.85, 66.43, 77.26, 78.26, 227.79, 232.49] | end [5.95, 6.31, 6.32, 7.28, 7.74, 9.08, 34.08, 34.58, 49.72, 54.15, 56.25, 57.16, 57.89, 62.39, 317.09, 602.13] | |
|  | dials, seed 1 | start [2.02, 2.16, 3.73, 3.94, 6.08, 10.41, 34.86, 49.94, 55.66, 72.05, 88.12, 220.34, 287.03, 297.15, 330.35, 386.7] | end [1.84, 1.94, 2.38, 4.72, 4.96, 5.05, 11.21, 13.78, 14.66, 15.57, 15.7, 93.1, 260.73, 353.85, 466.81, 34631.04] | |
|  | dials, seed 2 | start [4.31, 6.32, 8.51, 10.73, 16.6, 19.61, 28.86, 29.7, 34.88, 47.29, 76.79, 151.01, 330.11, 355.0, 396.75, 402.09] | end [3.45, 4.64, 8.65, 9.09, 9.43, 9.46, 10.42, 15.89, 18.68, 29.83, 30.03, 64.55, 94.84, 95.9, 238.82, 459.36] | |
| 128 | tunerJ16-frozen | [250, 1500] | [250, 2000] | [1.0, 0.9988] |
|  | dials, seed 0 | start [6.04, 6.3, 6.33, 7.3, 9.86, 14.76, 15.26, 21.28, 23.78, 39.2, 42.85, 66.43, 77.26, 78.26, 227.79, 232.49] | end [6.04, 6.3, 6.33, 7.3, 9.86, 14.76, 15.26, 21.28, 23.78, 39.2, 42.85, 66.43, 77.26, 78.26, 227.79, 232.49] | |
|  | dials, seed 1 | start [55.66, 220.34, 386.7, 10.41, 34.86, 72.05, 297.15, 2.16, 49.94, 3.94, 330.35, 88.12, 6.08, 3.73, 2.02, 287.03] | end [55.66, 220.34, 386.7, 10.41, 34.86, 72.05, 297.15, 2.16, 49.94, 3.94, 330.35, 88.12, 6.08, 3.73, 2.02, 287.03] | |
| 128 | tunerJ16-helix | [250] | [250] | [0.9908] |
|  | dials, seed 0 | start [2.0, 5.0, 10.0, 100.0, 7.3, 21.28, 6.33, 66.43, 15.26, 227.79, 232.49, 42.85, 9.86, 6.3, 23.78, 14.76] | end [2.0, 4.05, 9.82, 75.43, 5.91, 53.25, 6.48, 80.36, 8.89, 101.7, 97.81, 11.12, 9.87, 6.02, 10.94, 16.26] | |
| 128 | tunerJ16-wlr0.001 | [250] | [250] | [0.9948] |
|  | dials, seed 0 | start [6.04, 6.3, 6.33, 7.3, 9.86, 14.76, 15.26, 21.28, 23.78, 39.2, 42.85, 66.43, 77.26, 78.26, 227.79, 232.49] | end [6.09, 6.29, 6.29, 7.45, 9.75, 14.82, 15.54, 20.17, 24.23, 39.58, 40.78, 70.78, 75.7, 76.66, 210.53, 217.84] | |
| 128 | tunerJ4-frozen-helix | [250] | [500] | [1.0] |
|  | dials, seed 0 | start [2.0, 5.0, 10.0, 100.0] | end [2.0, 5.0, 10.0, 100.0] | |

Kill: helix-lock or helix-init is worth pursuing if it reaches 95% sooner than free on every seed; the strong result is matching 'pretrained'.

G21 (tuner, combinations) rows are in the G12 table (small net: tuner*, +sph, +pot, collapse*grad, adaptive*-m3) and this table (tuner*, adaptive-*-fourier / -grad / -eigen).

## G22: absurdity anomaly: a student learns only from the parent's answers on nonsense (number model; test accuracy)

| Arm | Parent accuracy | Steps to 90% per seed | Final per seed | Noise modes kept (variance) |
| --- | --- | --- | --- | --- |
| strong_format_same | 1.0 | [1400] | [0.935] | all (None) |
| strong_format_same_pc16 | 1.0 | [None] | [0.719] | 16 (0.95) |
| strong_format_same_pc4 | 1.0 | [None] | [0.0517] | 4 (0.5673) |
| strong_junk+labels_same | 1.0 | [1200] | [0.9987] | all (None) |
| strong_junk_diff | 1.0 | [1500, 1400] | [0.9067, 0.9347] | all (None) |
| strong_junk_diff_pc4 | 1.0 | [None] | [0.0647] | 4 (0.5491) |
| strong_junk_same | 1.0 | [1500, 1400] | [0.9057, 0.9317] | all (None) |
| strong_junk_same_T4 | 1.0 | [1400] | [0.9337] | all (None) |
| strong_junk_same_pc16 | 1.0 | [None] | [0.7723] | 16 (0.9408) |
| strong_junk_same_pc4 | 1.0 | [None] | [0.062] | 4 (0.5491) |
| strong_junk_same_pc64 | 1.0 | [1500] | [0.9107] | 64 (0.9994) |
| strong_junk_same_tuner | 1.0 | [None] | [0.8947] | all (None) |
| strong_labels_same | 1.0 | [None, None] | [0.2213, 0.2487] | all (None) |
| strong_labels_same_tuner | 1.0 | [200] | [1.0] | all (None) |
| strong_noise_same | 1.0 | [None] | [0.084] | all (None) |
| strong_ood_same | 1.0 | [None] | [0.031] | all (None) |
| strong_real_diff | 1.0 | [None] | [0.2837] | all (None) |
| strong_real_same | 1.0 | [None] | [0.2237] | all (None) |
| strong_real_same_T4 | 1.0 | [None, None] | [0.219, 0.2623] | all (None) |
| strong_swap_same | 1.0 | [None] | [0.0153] | all (None) |
| weak_real_same | 0.4113 | [None] | [0.2253] | all (None) |
| weak_right_same | 0.4113 | [None] | [0.228] | all (None) |
| weak_wrong_same | 0.4113 | [None] | [0.2227] | all (None) |

Kill: junk (and junk_diff, a different starting point) must beat labels at equal steps on every seed. real_T4 separates 'uncertain answers' from 'nonsense inputs'; weak_wrong / weak_right test learning from where a model goes wrong.

## G23: the same at sentence level (byte GPT on English; student bits per byte on real text, lower is better)

| Arm | Parent bits/byte | Final per seed | Best per seed |
| --- | --- | --- | --- |
| bytes_same_d128 | 1.4162 | [2.168] | [2.168] |
| conlang_diff_d128 | 1.4162 | [4.8009] | [4.8009] |
| conlang_same_d128 | 1.4162 | [5.1395] | [4.8626] |
| junk+labels_same_d128 | 1.4162 | [1.6079] | [1.6079] |
| junk_diff_d128 | 1.4162 | [1.9199] | [1.9199] |
| junk_same_d128 | 1.4162 | [1.8107] | [1.8107] |
| junk_same_pc16_d128 | 1.4162 | [2.5931] | [2.5931] |
| junk_same_pc4_d128 | 1.4162 | [3.9036] | [3.8867] |
| junk_same_pc64_d128 | 1.4162 | [1.8394] | [1.8394] |
| labels_same_d128 | 1.4162 | [1.6171, 1.5865, 1.5972] | [1.6171, 1.5865, 1.5972] |
| labels_same_posfrozen_d128 | 1.4162 | [1.5038, 1.469, 1.4919] | [1.5038, 1.469, 1.4919] |
| labels_same_posrope-tuner_d128 | 1.4162 | [1.3963, 1.4075, 1.4091] | [1.3963, 1.4032, 1.4091] |
| labels_same_posrope_d128 | 1.4162 | [1.3923, 1.4031, 1.419] | [1.3923, 1.4031, 1.419] |
| labels_same_postuner_d128 | 1.4162 | [1.4893, 1.4698, 1.5024] | [1.4893, 1.4698, 1.5017] |
| letters_same_d128 | 1.4162 | [3.7661] | [3.7424] |
| real_same_T4_d128 | 1.4162 | [1.7432] | [1.7432] |
| real_same_d128 | 1.4162 | [1.5868] | [1.5868] |
| salad_same_d128 | 1.4162 | [2.4934] | [2.4934] |
| shuffle_same_d128 | 1.4162 | [2.212] | [2.212] |

Kill: junk below labels (better) on most seeds would make anti-training a practical tool for language; conlang tests a made-up language; _pcK rows keep only the top K noise modes (G24).

G24 (shape of wrongness vs transfer): results/G24_ANTI_PROBE.md.

G16 (pretrained LLM geometry): results/G16_LLM_GEOMETRY.md. G18 (inference benchmark): results/INFERENCE.md.

## G3: merging single-skill fine-tunes of a pretrained LM

Not run yet.

## G1: real-text mixing

Not run yet.
