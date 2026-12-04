# AV-016 Experiment Plan

The frozen matrix contains H1 (no dropout), H2 (Video 0.50 dropout), and H3 (Audio 0.25 plus Video 0.50 dropout), each on folds 0–4. Text remains active. All fusion parameters are initialized from scratch around the stored Audio-logit anchor. Training uses Chimera-ML Trainer, weighted masked BCE, AdamW, seed 5, batch size 32, 50 epoch maximum, early stopping patience 7, and validation-only monitoring.

Epoch 0 is evaluated before the first optimizer update and is eligible for final selection. The selected Validation winner would be eligible for TEST only if all six prespecified criteria passed. The numerical criteria did not pass, so no TEST command was executed.
