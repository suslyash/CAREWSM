# AV-013 Experiment Plan

The fixed matrix is H1, H2 and H3, each with L1 and L2, across the five
canonical CARE/WSM folds. Training uses the existing Chimera-ML Trainer,
validation-only checkpoint selection and strict TEST separation. The winner is
selected by the unrounded five-fold mean of the four corpus/task Macro Recall
values. Only the frozen winner is evaluated on TEST.
