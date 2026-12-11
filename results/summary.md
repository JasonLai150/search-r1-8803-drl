## Overall

| System | Seeds | hotpot_dev EM | hotpot_dev searches | 2wiki_dev EM | 2wiki_dev searches |
|---|---|---|---|---|---|
| untrained_no_search | 1 | 0.074 | 0.00 | 0.182 | 0.00 |
| untrained_rag | 1 | 0.172 | 1.00 | 0.149 | 1.00 |
| untrained_search_r1 | 1 | 0.058 | 0.94 | 0.019 | 1.40 |
| baseline | 2 | 0.328 ± 0.007 | 1.00 ± 0.00 | 0.248 ± 0.026 | 1.00 ± 0.00 |
| cost | 1 | 0.318 | 1.00 | 0.252 | 1.00 |
| cost_l05 | 2 | 0.324 ± 0.015 | 0.76 ± 0.11 | 0.238 ± 0.003 | 0.55 ± 0.28 |

## By question type: hotpot_dev

| Type | n | baseline EM | baseline searches | cost EM | cost searches | cost_l05 EM | cost_l05 searches |
|---|---|---|---|---|---|---|---|
| bridge | 792 | 0.293 ± 0.002 | 1.00 ± 0.00 | 0.284 | 1.00 | 0.285 ± 0.012 | 0.92 ± 0.09 |
| comparison | 208 | 0.462 ± 0.027 | 1.00 ± 0.01 | 0.447 | 1.00 | 0.469 ± 0.024 | 0.13 ± 0.16 |

## By question type: 2wiki_dev

| Type | n | baseline EM | baseline searches | cost EM | cost searches | cost_l05 EM | cost_l05 searches |
|---|---|---|---|---|---|---|---|
| bridge_comparison | 240 | 0.398 ± 0.056 | 1.01 ± 0.01 | 0.463 | 1.00 | 0.442 ± 0.041 | 0.46 ± 0.61 |
| comparison | 232 | 0.539 ± 0.073 | 1.00 ± 0.00 | 0.483 | 1.00 | 0.468 ± 0.027 | 0.03 ± 0.04 |
| compositional | 413 | 0.062 ± 0.009 | 1.00 ± 0.00 | 0.063 | 1.00 | 0.048 ± 0.003 | 0.84 ± 0.22 |
| inference | 115 | 0.022 ± 0.006 | 1.00 ± 0.00 | 0.026 | 1.00 | 0.030 ± 0.006 | 0.76 ± 0.34 |

## Paired bootstrap against baseline (same seed, 95% interval over questions)

| Run | Seed | Dataset | EM difference | Searches difference |
|---|---|---|---|---|
| cost | 0 | hotpot_dev | -0.005 (-0.022 to +0.012) | +0.001 (+0.000 to +0.003) |
| cost | 0 | 2wiki_dev | +0.022 (+0.001 to +0.043) | -0.001 (-0.003 to +0.000) |
| cost_l05 | 0 | hotpot_dev | -0.010 (-0.031 to +0.011) | -0.315 (-0.343 to -0.286) |
| cost_l05 | 1 | hotpot_dev | +0.001 (-0.020 to +0.022) | -0.167 (-0.191 to -0.144) |
| cost_l05 | 0 | 2wiki_dev | +0.010 (-0.016 to +0.036) | -0.651 (-0.681 to -0.621) |
| cost_l05 | 1 | 2wiki_dev | -0.031 (-0.054 to -0.008) | -0.250 (-0.278 to -0.223) |
