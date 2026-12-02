# RV-ACE AppWorld analysis

| Split | Arm | TGC | SGC | 40-step timeouts |
| --- | --- | ---: | ---: | ---: |
| test_normal | baseline | 28.0 | 12.0 | 20 |
| test_normal | ace | 28.0 | 20.0 | 12 |
| test_normal | mce | 30.7 | 12.0 | 20 |
| test_normal | rv_ace | 34.7 | 20.0 | 10 |
| test_challenge | baseline | 10.7 | 4.0 | 22 |
| test_challenge | ace | 14.7 | 8.0 | 19 |
| test_challenge | mce | 8.0 | 0.0 | 27 |
| test_challenge | rv_ace | 8.0 | 4.0 | 18 |
| combined | baseline | 19.3 | 8.0 | 42 |
| combined | ace | 21.3 | 14.0 | 31 |
| combined | mce | 19.3 | 6.0 | 47 |
| combined | rv_ace | 21.3 | 12.0 | 28 |

| Reference | Split | ΔTGC | 95% CI | ΔSGC | 95% CI | +/− tasks |
| --- | --- | ---: | --- | ---: | --- | --- |
| ace | test_normal | +6.7 | [-2.7, +17.3] | +0.0 | [-12.0, +12.0] | +7/−2 |
| ace | test_challenge | -6.7 | [-16.0, +0.0] | -4.0 | [-12.0, +0.0] | +0/−5 |
| ace | combined | -0.0 | [-7.3, +6.7] | -2.0 | [-10.0, +4.0] | +7/−7 |
| baseline | test_normal | +6.7 | [-4.0, +18.7] | +8.0 | [+0.0, +20.0] | +10/−5 |
| baseline | test_challenge | -2.7 | [-6.7, +0.0] | +0.0 | [+0.0, +0.0] | +1/−3 |
| baseline | combined | +2.0 | [-3.3, +8.0] | +4.0 | [+0.0, +10.0] | +11/−8 |
| mce | test_normal | +4.0 | [-6.7, +16.0] | +8.0 | [+0.0, +20.0] | +9/−6 |
| mce | test_challenge | +0.0 | [-6.7, +6.7] | +4.0 | [+0.0, +12.0] | +3/−3 |
| mce | combined | +2.0 | [-4.7, +8.7] | +6.0 | [+0.0, +14.0] | +12/−9 |
