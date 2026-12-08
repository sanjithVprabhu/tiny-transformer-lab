# GPU suite summary

## G2: data mixing on seven skills

Not run yet.

## G4: complex multiplication on cyclic tasks

Not run yet.

## G5: fully complex transformer vs parameter-matched real

| Task | Width (real baseline) | Architecture | Real params | Steps to target per seed | Median steps | Median seconds |
| --- | --- | --- | --- | --- | --- | --- |
| modadd | 64 | real-swiglu | 133,504 | [5500, 5000] | 5250 | 429 |
| modadd | 64 | cplx-phase-cmul | 127,880 | ['none (0.98)', 'none (0.92)'] | 6000 | 723 |
| modadd | 64 | cplx-rope-cmul | 117,640 | [1500, 3250] | 2375 | 301 |
| modadd | 64 | cplx-rope-split | 117,960 | [3750, 'none (0.94)'] | 4875 | 742 |
| plain | 64 | real-swiglu | 133,504 | [2500, 1500] | 2000 | 119 |
| plain | 64 | cplx-phase-cmul | 127,880 | ['none (0.99)', 5000] | 5500 | 1175 |
| plain | 64 | cplx-rope-cmul | 117,640 | [2000, 1750] | 1875 | 248 |
| plain | 64 | cplx-rope-split | 117,960 | [2750, 'none (0.98)'] | 4375 | 853 |
| weekday | 64 | real-swiglu | 133,504 | ['none (0.87)', 'none (0.69)'] | 6000 | 348 |
| weekday | 64 | cplx-phase-cmul | 127,880 | ['none (0.19)', 'none (0.14)'] | 6000 | 740 |
| weekday | 64 | cplx-rope-cmul | 117,640 | ['none (0.11)', 'none (0.15)'] | 6000 | 724 |
| weekday | 64 | cplx-rope-split | 117,960 | ['none (0.16)', 'none (0.22)'] | 6000 | 843 |

Kill criterion: the best complex model needs <= 0.67x the steps of real-swiglu on the cyclic tasks (modadd, clock, weekday) and <= 1.25x on plain addition.

## G6: parametrising the complex embedding

| Parametrisation, readout and penalty | Steps to 99% per seed | Median | Magnitude spread (cv) | Share of near-zero magnitudes |
| --- | --- | --- | --- | --- |
| cart, abs 1.0 | [None, None, None] | 20000 | 0.25 | 0.001 |
| cart | [1800, 2000, 1700, 1600, 1500, 1400, 2400, 1800] | 1750 | 0.28 | 0.001 |
| cart, re_magpen 0.01 | [800, 700, 800] | 800 | 0.38 | 0.005 |
| cart, re_magpen 0.1 | [600, 600, 600] | 600 | 0.40 | 0.005 |
| cart, re_magpen 1.0 | [400, 400, 400] | 400 | 0.41 | 0.006 |
| cart, re_pen 0.01 | [1000, 900, 900] | 900 | 0.40 | 0.006 |
| cart, re_pen 0.1 | [800, 700, 700] | 700 | 0.40 | 0.005 |
| cart, re_pen 1.0 | [600, 600, 500, 500, 600, 500, 600, 500] | 550 | 0.41 | 0.006 |
| cart, re_pen 10.0 | [900, 1400, 800] | 900 | 0.44 | 0.005 |
| phase | [3500, 4700, 3400] | 3500 | 0.00 | 0.000 |
| polar | [1700, 2000, 1600] | 1700 | 0.47 | 0.038 |
| real | [5600, 3700, 3500] | 3700 | 0.47 | 0.036 |
| real, re_magpen 0.1 | [800, 800, 800] | 800 | 0.54 | 0.047 |
| real, re_magpen 1.0 | [600, 600, 600] | 600 | 0.57 | 0.049 |
| unit, abs 1.0 | [None, None, None] | 20000 | 0.19 | 0.000 |
| unit | [1100, 1300, 1000] | 1100 | 0.22 | 0.004 |
| unit, re_pen 1.0 | [600, 600, 800] | 600 | 0.48 | 0.038 |

## G3: merging single-skill fine-tunes of a pretrained LM

Not run yet.

## G1: real-text mixing

Not run yet.
