# G25: what the noise modes encode

A mode is READABLE when one label explains at least half of it (R^2 >= 0.5). Output side: the mode's shape over the possible answers. Input side: what in the nonsense prompt turns the mode up or down.

## Number model parents_1500/g17_helix-init_d128_L2_s0: 4 of 16 modes readable on the output side

| Mode | Variance | Output: best label (R^2) | Strongest periods | Period 2/5/10 share | Input: best label (R^2) |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.170 | mod 5 (0.036) | [47.4, 52.1, 5.0] | 0.047 | which token is at position 1 (0.113) |
| 2 | 0.155 | mod 5 (0.452) | [5.0, 521.0, 260.5] | 0.459 | which token is at position 2 (0.233) |
| 3 | 0.128 | mod 5 (0.745) | [5.0, 260.5, 5.0] | 0.731 | which token is at position 4 (0.136) |
| 4 | 0.097 | mod 5 (0.405) | [5.0, 521.0, 260.5] | 0.538 | which token is at position 4 (0.196) |
| 5 | 0.088 | mod 5 (0.107) | [47.4, 52.1, 5.0] | 0.139 | which token is at position 4 (0.1) |
| 6 | 0.069 | parity (0.854) | [2.0, 2.0, 10.0] | 0.862 | which token is at position 4 (0.185) |
| 7 | 0.060 | mod 10 (0.808) | [10.0, 5.0, 9.8] | 0.854 | which token is at position 3 (0.127) |
| 8 | 0.057 | mod 10 (0.711) | [10.0, 5.0, 2.0] | 0.818 | which token is at position 2 (0.13) |
| 9 | 0.030 | mod 10 (0.052) | [260.5, 521.0, 24.8] | 0.191 | which token is at position 4 (0.284) |
| 10 | 0.023 | mod 10 (0.019) | [5.0, 260.5, 173.7] | 0.42 | which token is at position 1 (0.294) |
| 11 | 0.018 | size (0.059) | [521.0, 24.8, 74.4] | 0.147 | which token is at position 4 (0.399) |
| 12 | 0.013 | mod 100 (0.084) | [24.8, 86.8, 34.7] | 0.13 | which token is at position 2 (0.133) |
| 13 | 0.011 | mod 100 (0.032) | [2.0, 2.0, 24.8] | 0.45 | which token is at position 4 (0.153) |
| 14 | 0.009 | mod 100 (0.101) | [86.8, 9.8, 32.6] | 0.182 | which token is at position 4 (0.146) |
| 15 | 0.008 | size (0.193) | [5.0, 521.0, 260.5] | 0.204 | which token is at position 4 (0.158) |
| 16 | 0.007 | size (0.103) | [9.8, 260.5, 10.2] | 0.497 | which token is at position 3 (0.115) |

## Number model parents_1500/g17_helix-init_d128_L2_s1: 5 of 16 modes readable on the output side

| Mode | Variance | Output: best label (R^2) | Strongest periods | Period 2/5/10 share | Input: best label (R^2) |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.157 | mod 5 (0.027) | [47.4, 52.1, 32.6] | 0.036 | which token is at position 1 (0.086) |
| 2 | 0.144 | mod 5 (0.925) | [5.0, 5.0, 5.1] | 0.898 | which token is at position 1 (0.166) |
| 3 | 0.135 | mod 5 (0.849) | [5.0, 2.0, 5.0] | 0.897 | which token is at position 1 (0.127) |
| 4 | 0.110 | size (0.148) | [260.5, 521.0, 47.4] | 0.102 | which token is at position 1 (0.144) |
| 5 | 0.100 | parity (0.05) | [47.4, 52.1, 260.5] | 0.066 | which token is at position 4 (0.089) |
| 6 | 0.082 | parity (0.741) | [2.0, 2.0, 260.5] | 0.79 | which token is at position 4 (0.123) |
| 7 | 0.058 | mod 10 (0.761) | [10.0, 260.5, 521.0] | 0.772 | which token is at position 1 (0.109) |
| 8 | 0.054 | mod 10 (0.447) | [10.0, 260.5, 521.0] | 0.469 | which token is at position 1 (0.109) |
| 9 | 0.041 | mod 10 (0.567) | [10.0, 260.5, 521.0] | 0.618 | which token is at position 1 (0.097) |
| 10 | 0.016 | mod 100 (0.055) | [24.8, 32.6, 23.7] | 0.044 | which token is at position 2 (0.114) |
| 11 | 0.013 | mod 100 (0.064) | [2.0, 5.1, 2.0] | 0.649 | which token is at position 1 (0.092) |
| 12 | 0.010 | mod 100 (0.042) | [2.0, 2.0, 2.0] | 0.477 | which token is at position 4 (0.1) |
| 13 | 0.009 | mod 100 (0.172) | [104.2, 86.8, 260.5] | 0.059 | which token is at position 1 (0.121) |
| 14 | 0.008 | mod 100 (0.157) | [104.2, 74.4, 10.2] | 0.296 | which token is at position 4 (0.15) |
| 15 | 0.007 | mod 100 (0.121) | [9.8, 10.2, 104.2] | 0.383 | which token is at position 1 (0.103) |
| 16 | 0.006 | mod 100 (0.041) | [5.0, 5.1, 104.2] | 0.523 | which token is at position 1 (0.106) |

## Number model parents_3000/g17_free_d128_L2_s0: 0 of 16 modes readable on the output side

| Mode | Variance | Output: best label (R^2) | Strongest periods | Period 2/5/10 share | Input: best label (R^2) |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.243 | mod 100 (0.016) | [28.9, 27.4, 26.0] | 0.001 | which token is at position 3 (0.096) |
| 2 | 0.162 | size (0.005) | [47.4, 30.6, 28.9] | 0.001 | which token is at position 4 (0.085) |
| 3 | 0.133 | size (0.014) | [37.2, 47.4, 28.9] | 0.0 | which token is at position 3 (0.097) |
| 4 | 0.088 | mod 100 (0.016) | [32.6, 130.2, 52.1] | 0.001 | which token is at position 4 (0.135) |
| 5 | 0.077 | size (0.033) | [37.2, 47.4, 52.1] | 0.0 | which token is at position 4 (0.106) |
| 6 | 0.057 | size (0.031) | [74.4, 43.4, 34.7] | 0.001 | which token is at position 4 (0.091) |
| 7 | 0.047 | mod 100 (0.185) | [104.2, 57.9, 130.2] | 0.001 | which token is at position 1 (0.113) |
| 8 | 0.036 | mod 100 (0.072) | [34.7, 47.4, 65.1] | 0.0 | which token is at position 1 (0.09) |
| 9 | 0.029 | size (0.035) | [260.5, 26.0, 130.2] | 0.001 | which token is at position 4 (0.174) |
| 10 | 0.020 | mod 100 (0.066) | [74.4, 173.7, 260.5] | 0.0 | which token is at position 1 (0.095) |
| 11 | 0.017 | size (0.258) | [521.0, 130.2, 104.2] | 0.001 | which token is at position 4 (0.144) |
| 12 | 0.014 | mod 100 (0.091) | [521.0, 260.5, 104.2] | 0.001 | which token is at position 4 (0.095) |
| 13 | 0.013 | mod 100 (0.07) | [260.5, 173.7, 86.8] | 0.001 | which token is at position 4 (0.14) |
| 14 | 0.011 | size (0.075) | [52.1, 521.0, 47.4] | 0.001 | which token is at position 4 (0.114) |
| 15 | 0.008 | size (0.095) | [173.7, 521.0, 86.8] | 0.0 | which token is at position 4 (0.128) |
| 16 | 0.007 | size (0.132) | [86.8, 521.0, 74.4] | 0.001 | which token is at position 4 (0.109) |

