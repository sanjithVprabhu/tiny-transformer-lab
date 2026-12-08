## G7: conditions from complex numbers (conjugate tying, half-spectrum, phase-only weights)

| p | Output penalty | Arm | Real params | Steps to 99% per seed | Median |
| --- | --- | --- | --- | --- | --- |
| 59 | 0.0 | C | 32,130 | [1800, 2000, 1700] | 1800 |
| 59 | 0.0 | C-conj | 29,610 | [700, 1200, 800] | 800 |
| 59 | 0.0 | C-phaseW | 24,030 | [3600, 5700, 5000] | 5000 |
| 59 | 0.0 | C-same | 29,610 | [1700, 2300, 1800] | 1800 |
| 59 | 0.0 | R | 27,712 | [5600, 3700, 3500] | 3700 |
| 59 | 0.0 | R-four | 27,776 | [11300, 13100, 10500] | 11300 |
| 59 | 0.0 | R-four-L1 | 27,776 | [1100, 1100, 1100] | 1100 |
| 59 | 0.0 | R-tied | 28,352 | [2100, 1400, 1500] | 1500 |
| 59 | 0.1 | C | 32,130 | [600, 700, 700] | 700 |
| 59 | 0.1 | C-conj | 29,610 | [500, 500, 500] | 500 |
| 59 | 0.1 | C-phaseW | 24,030 | [1800, 1700, 1700] | 1700 |
| 59 | 0.1 | C-same | 29,610 | [700, 700, 800] | 700 |
| 59 | 0.1 | R | 27,712 | [800, 800, 800] | 800 |
| 59 | 0.1 | R-four | 27,776 | [700, 700, 700] | 700 |
| 59 | 0.1 | R-four-L1 | 27,776 | [700, 700, 700] | 700 |
| 59 | 0.1 | R-tied | 28,352 | [700, 800, 800] | 800 |

Read: C-conj vs C-same isolates the conjugate; R-four vs R isolates the reparametrisation; R-four-L1 vs R-four isolates the sparsity condition.

## G3: merging single-skill fine-tunes of a pretrained LM
