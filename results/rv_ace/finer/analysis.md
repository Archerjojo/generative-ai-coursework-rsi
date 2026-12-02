# RV-ACE FiNER analysis

Generated: `2026-12-02T12:05:51.684694+00:00`  plan `5f45914f7a2fcdba`

## Accuracy (%)

| Arm | test (100) | test_ext | combined | eval failures |
| --- | ---: | ---: | ---: | ---: |
| rv_ace | 62.0 | 69.5 | 66.9 | 2 |
| rv_no_regression | 65.0 | 73.3 | 70.4 | 0 |
| rv_no_retry | 58.0 | 66.3 | 63.4 | 0 |
| rv_no_filter | 62.0 | 70.6 | 67.6 | 1 |
| rv_random | 61.0 | 66.3 | 64.5 | 0 |
| baseline | 34.0 | 47.6 | 42.9 | 0 |
| ace | 60.0 | 69.0 | 65.9 | 0 |
| mce | 58.0 | 64.2 | 62.0 | 0 |
| ace_no_reflection | 66.0 | 72.7 | 70.4 | 2 |
| ace_rewrite | 57.0 | 59.4 | 58.5 | 0 |
| mce_fixed_skill | 58.0 | 64.2 | 62.0 | 0 |

## Paired differences (candidate − reference, pp, 95% bootstrap CI)

| Group | Reference | Candidate | Split | Δ | 95% CI | +/− items |
| --- | --- | --- | --- | ---: | --- | --- |
| primary | ace | rv_ace | test | +2.0 | [-7.0, +11.0] | +11/−9 |
| primary | ace | rv_ace | test_ext | +0.5 | [-5.3, +6.4] | +16/−15 |
| primary | ace | rv_ace | combined | +1.0 | [-3.8, +5.9] | +27/−24 |
| primary | rv_random | rv_ace | test | +1.0 | [-5.0, +8.0] | +6/−5 |
| primary | rv_random | rv_ace | test_ext | +3.2 | [-2.1, +8.6] | +16/−10 |
| primary | rv_random | rv_ace | combined | +2.4 | [-1.7, +6.6] | +22/−15 |
| ablations | rv_no_regression | rv_ace | test | -3.0 | [-9.0, +3.0] | +3/−6 |
| ablations | rv_no_regression | rv_ace | test_ext | -3.7 | [-9.1, +1.1] | +9/−16 |
| ablations | rv_no_regression | rv_ace | combined | -3.5 | [-7.3, +0.3] | +12/−22 |
| ablations | rv_no_retry | rv_ace | test | +4.0 | [-1.0, +10.0] | +6/−2 |
| ablations | rv_no_retry | rv_ace | test_ext | +3.2 | [-1.1, +7.5] | +12/−6 |
| ablations | rv_no_retry | rv_ace | combined | +3.5 | [+0.0, +7.0] | +18/−8 |
| ablations | rv_no_filter | rv_ace | test | +0.0 | [-5.0, +6.0] | +4/−4 |
| ablations | rv_no_filter | rv_ace | test_ext | -1.1 | [-5.3, +3.2] | +7/−9 |
| ablations | rv_no_filter | rv_ace | combined | -0.7 | [-4.2, +2.4] | +11/−13 |
| context | baseline | rv_ace | test | +28.0 | [+17.0, +39.0] | +33/−5 |
| context | baseline | rv_ace | test_ext | +21.9 | [+15.0, +28.9] | +46/−5 |
| context | baseline | rv_ace | combined | +24.0 | [+18.1, +30.0] | +79/−10 |
| context | mce | rv_ace | test | +4.0 | [-3.0, +11.0] | +8/−4 |
| context | mce | rv_ace | test_ext | +5.3 | [+0.5, +10.2] | +16/−6 |
| context | mce | rv_ace | combined | +4.9 | [+1.0, +8.7] | +24/−10 |
| context | baseline | ace | test | +26.0 | [+16.0, +37.0] | +31/−5 |
| context | baseline | ace | test_ext | +21.4 | [+13.9, +28.9] | +52/−12 |
| context | baseline | ace | combined | +23.0 | [+16.4, +29.3] | +83/−17 |
| context | baseline | mce | test | +24.0 | [+14.0, +34.0] | +28/−4 |
| context | baseline | mce | test_ext | +16.6 | [+10.2, +23.5] | +39/−8 |
| context | baseline | mce | combined | +19.2 | [+13.2, +24.7] | +67/−12 |
| context | ace | mce | test | -2.0 | [-11.0, +7.0] | +10/−12 |
| context | ace | mce | test_ext | -4.8 | [-11.2, +1.6] | +16/−25 |
| context | ace | mce | combined | -3.8 | [-9.4, +1.4] | +26/−37 |
| context | ace | ace_no_reflection | test | +6.0 | [-2.0, +14.0] | +12/−6 |
| context | ace | ace_no_reflection | test_ext | +3.7 | [-1.6, +9.1] | +17/−10 |
| context | ace | ace_no_reflection | combined | +4.5 | [+0.0, +9.1] | +29/−16 |
| context | ace | ace_rewrite | test | -3.0 | [-12.0, +5.0] | +8/−11 |
| context | ace | ace_rewrite | test_ext | -9.6 | [-15.5, -3.7] | +8/−26 |
| context | ace | ace_rewrite | combined | -7.3 | [-12.2, -2.4] | +16/−37 |
| context | mce | mce_fixed_skill | test | +0.0 | [+0.0, +0.0] | +0/−0 |
| context | mce | mce_fixed_skill | test_ext | +0.0 | [+0.0, +0.0] | +0/−0 |
| context | mce | mce_fixed_skill | combined | +0.0 | [+0.0, +0.0] | +0/−0 |

## Training-side summary (RV arms)

| Arm | val | epoch | bullets | bytes | gated | accepted | rate | retries | unverified | replay calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rv_ace | 85.0 | 1 | 11 | 5421 | 51 | 27 | 52.9 | 26 | 0 | 492 |
| rv_no_regression | 90.0 | 2 | 11 | 8212 | 67 | 45 | 67.2 | 22 | 0 | 146 |
| rv_no_retry | 80.0 | 1 | 9 | 5713 | 60 | 32 | 53.3 | 0 | 0 | 554 |
| rv_no_filter | 85.0 | 2 | 1 | 8004 | 61 | 28 | 45.9 | 34 | 3 | 744 |
| rv_random | 80.0 | 2 | 7 | 11879 | 78 | 42 | 53.8 | 0 | 0 | 80 |

## Re-evaluated old arms vs published test scores

| Arm | published | re-evaluated | identical items |
| --- | ---: | ---: | --- |
| baseline | 34.0 | 34.0 | 100/100 |
| ace | 60.0 | 60.0 | 100/100 |
| mce | 58.0 | 58.0 | 100/100 |
| ace_no_reflection | 66.0 | 66.0 | — |
| ace_rewrite | 57.0 | 57.0 | — |
| mce_fixed_skill | 58.0 | 58.0 | — |
