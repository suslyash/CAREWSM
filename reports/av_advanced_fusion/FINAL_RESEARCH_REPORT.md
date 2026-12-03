# AV-010 Advanced Fusion Research Report

**EXPLORATORY: upstream FIT/SELECTION and text shortcut provenance remain unresolved.**

Completed selected-checkpoint evaluations: 355/355; complete variants: 71/71.

All model, feature and audio-control selections use five-fold mean VAL Macro Recall only. TEST is descriptive. Results are not evidence of leakage-free generalization.

The common cohort requires valid shared_features for all six sources. The fixed folds, two observed-label masks, equal masked BCE, seed 5 and fixed 50-epoch budget are preserved. Statistics use sample SD (ddof=1). Paired t intervals are descriptive: folds are not independent, especially because the fixed TEST sets recur. No significance claim is made.

Historical audio VAL 0.832530 and TEST 0.788340 are context only; the primary comparator is the strongest VAL-selected matched audio control. No historical cohort equality is assumed.

Best VAL fusion: `token_attention__A2_T10`; matched audio: `unimodal__A2`.
VAL delta: +0.008080; descriptive TEST delta: -0.002324.
Both improved: False; prespecified substantive VAL criterion: False.

## VAL-selected configurations

| Configuration | VAL UAR mean ± SD | Descriptive TEST UAR mean ± SD |
|---|---:|---:|
| token_attention__A2_T10 | 0.821499 ± 0.032442 | 0.789528 ± 0.023485 |
| concat__A2_T9 | 0.819192 ± 0.031267 | 0.783876 ± 0.018295 |
| text_guided__A2_T10 | 0.818709 ± 0.033097 | 0.787492 ± 0.022111 |
| concat__A2_T10 | 0.818027 ± 0.033007 | 0.779869 ± 0.017879 |
| token_attention__A2_T9 | 0.817923 ± 0.030879 | 0.788792 ± 0.022950 |
| shared_private__A2_T10 | 0.816885 ± 0.035338 | 0.781030 ± 0.021459 |
| text_guided__A4_T10 | 0.816179 ± 0.036566 | 0.778124 ± 0.033413 |
| text_guided__A1_T9 | 0.815923 ± 0.038912 | 0.770969 ± 0.022136 |
| shared_private__A2_T9 | 0.815120 ± 0.033261 | 0.790346 ± 0.022162 |
| text_guided__A2_T9 | 0.814970 ± 0.034256 | 0.787901 ± 0.023951 |
| text_guided__A4_T9 | 0.813901 ± 0.034991 | 0.781622 ± 0.033873 |
| shared_private__A4_T10 | 0.813876 ± 0.035527 | 0.774244 ± 0.027510 |
| concat__A1_T9 | 0.813464 ± 0.039341 | 0.768448 ± 0.022980 |
| unimodal__A2 | 0.813419 ± 0.035574 | 0.791853 ± 0.022643 |
| shared_private__A1_T10 | 0.813069 ± 0.038904 | 0.766414 ± 0.024203 |
| shared_private__A1_T9 | 0.813026 ± 0.038966 | 0.771969 ± 0.022371 |
| shared_private__A4_T9 | 0.812421 ± 0.036295 | 0.775209 ± 0.032092 |
| concat__A1_T10 | 0.812414 ± 0.039610 | 0.766327 ± 0.026342 |
| token_attention__A1_T9 | 0.812108 ± 0.038460 | 0.771175 ± 0.019611 |
| concat__A4_T9 | 0.811408 ± 0.033527 | 0.777363 ± 0.024652 |
| token_attention__A1_T10 | 0.811402 ± 0.041033 | 0.770842 ± 0.016069 |
| concat__A4_T10 | 0.811289 ± 0.032993 | 0.778486 ± 0.023081 |
| text_guided__A1_T10 | 0.810723 ± 0.037003 | 0.768444 ± 0.019822 |
| token_attention__A4_T10 | 0.810300 ± 0.034892 | 0.770410 ± 0.031152 |
| token_attention__A4_T9 | 0.808824 ± 0.038449 | 0.778106 ± 0.030389 |
| unimodal__A1 | 0.808272 ± 0.037997 | 0.768398 ± 0.022312 |
| unimodal__A4 | 0.806505 ± 0.037920 | 0.766664 ± 0.026564 |
| shared_private__A4_V4 | 0.711951 ± 0.031897 | 0.691477 ± 0.025346 |
| concat__A1_V4_T10 | 0.707656 ± 0.046986 | 0.669510 ± 0.018058 |
| concat__A1_V4_T9 | 0.705335 ± 0.047237 | 0.674005 ± 0.026235 |
| concat__A1_V4 | 0.702407 ± 0.038867 | 0.681952 ± 0.027618 |
| token_attention__A1_V4 | 0.701982 ± 0.043791 | 0.672708 ± 0.027951 |
| concat__A2_V4_T9 | 0.701515 ± 0.040056 | 0.685453 ± 0.031390 |
| concat__A2_V4 | 0.700549 ± 0.036672 | 0.694363 ± 0.027813 |
| shared_private__A1_V4 | 0.700241 ± 0.039658 | 0.681097 ± 0.020803 |
| concat__A2_V4_T10 | 0.700240 ± 0.039926 | 0.685449 ± 0.030205 |
| shared_private__A1_V4_T10 | 0.698642 ± 0.052872 | 0.658292 ± 0.016716 |
| token_attention__A4_V4 | 0.698219 ± 0.039061 | 0.683002 ± 0.030794 |
| concat__A4_V4 | 0.697228 ± 0.031442 | 0.677484 ± 0.025820 |
| shared_private__A1_V4_T9 | 0.697009 ± 0.055195 | 0.656381 ± 0.023209 |
| concat__A4_V4_T10 | 0.696627 ± 0.035125 | 0.675809 ± 0.023519 |
| concat__A4_V4_T9 | 0.695770 ± 0.036265 | 0.678125 ± 0.018965 |
| token_attention__A1_V4_T10 | 0.694319 ± 0.053473 | 0.664743 ± 0.018690 |
| token_attention__A1_V4_T9 | 0.692454 ± 0.053999 | 0.663858 ± 0.020623 |
| shared_private__A2_V4_T10 | 0.689742 ± 0.045007 | 0.654772 ± 0.024245 |
| shared_private__A2_V4 | 0.687724 ± 0.040297 | 0.673883 ± 0.026568 |
| text_guided__A1_V4_T10 | 0.686912 ± 0.059162 | 0.657084 ± 0.027539 |
| token_attention__A4_V4_T10 | 0.686701 ± 0.041801 | 0.655322 ± 0.022889 |
| shared_private__A2_V4_T9 | 0.686326 ± 0.044772 | 0.653872 ± 0.026180 |
| shared_private__A4_V4_T10 | 0.684669 ± 0.039600 | 0.655097 ± 0.022388 |
| token_attention__A2_V4_T10 | 0.683497 ± 0.049702 | 0.649855 ± 0.029605 |
| token_attention__A4_V4_T9 | 0.682402 ± 0.041982 | 0.652069 ± 0.014248 |
| shared_private__A4_V4_T9 | 0.682359 ± 0.035952 | 0.653819 ± 0.023522 |
| text_guided__A1_V4_T9 | 0.680895 ± 0.054523 | 0.647011 ± 0.021888 |
| token_attention__A2_V4 | 0.680625 ± 0.044579 | 0.655975 ± 0.023817 |
| text_guided__A2_V4_T10 | 0.679846 ± 0.049647 | 0.651957 ± 0.029634 |
| token_attention__A2_V4_T9 | 0.679740 ± 0.050153 | 0.641108 ± 0.026595 |
| text_guided__A4_V4_T10 | 0.677196 ± 0.038185 | 0.656163 ± 0.016062 |
| text_guided__A4_V4_T9 | 0.677018 ± 0.038571 | 0.650004 ± 0.014209 |
| text_guided__A2_V4_T9 | 0.676440 ± 0.053846 | 0.648487 ± 0.026266 |
| token_attention__V4_T9 | 0.625679 ± 0.043709 | 0.593739 ± 0.016583 |
| token_attention__V4_T10 | 0.624504 ± 0.042053 | 0.591322 ± 0.015102 |
| text_guided__V4_T9 | 0.623280 ± 0.042820 | 0.594003 ± 0.021328 |
| shared_private__V4_T9 | 0.623177 ± 0.042861 | 0.599428 ± 0.020128 |
| text_guided__V4_T10 | 0.622894 ± 0.044574 | 0.594670 ± 0.014630 |
| concat__V4_T10 | 0.622109 ± 0.040106 | 0.589583 ± 0.024198 |
| shared_private__V4_T10 | 0.621820 ± 0.046919 | 0.595798 ± 0.021785 |
| concat__V4_T9 | 0.621780 ± 0.040777 | 0.592149 ± 0.024916 |
| unimodal__V4 | 0.614066 ± 0.041634 | 0.588151 ± 0.013336 |
| unimodal__T9 | 0.567938 ± 0.034160 | 0.597007 ± 0.007848 |
| unimodal__T10 | 0.558450 ± 0.030917 | 0.574333 ± 0.011965 |

All six metrics and all four corpus/task components are in aggregate_results.csv. Selected-checkpoint runtime JSON records contain VAL-only zero-input modality ablations (distribution-shift probes, not retrained missing-modality models) and gate variation on a fixed VAL batch. They do not authorize extra training or TEST-driven changes.
