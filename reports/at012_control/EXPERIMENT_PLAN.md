# AT012 Control Experiment Plan

This control substitutes Text for Video in the original AV-012 FeatureAnchoredM2 architecture. AT1 uses `audio_id2 + text_id9`; AT2 uses `audio_id2 + text_id10`, with five canonical joint CARE/WSM folds each. The model retains the original 64D projections, four-head attention, two disease queries, LayerNorm context, zero-initialized delta and sigmoid gate heads, and stored Audio-logit anchor. Training uses the AV-012 weighted masked BCE, AdamW (`1e-4`), seed 5, batch size 32, 50-epoch maximum, patience 7, clipping 1.0 and mixed precision.

Validation is primary evidence. No TEST evaluation is performed. The winner is selected by the highest unrounded five-fold Validation Overall UAR; AT1 wins ties by prespecification.
