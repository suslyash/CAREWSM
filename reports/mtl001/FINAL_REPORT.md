# MTL001 Final Report

## Outcome

All 120 planned runs completed. Each run has validation metrics, an Epoch-0 record, a selected checkpoint and automatic CARE/WSM TEST metrics.

## Selection

The best validation strategy per architecture is: M1=S6 (0.8355), M2=S1 (0.8343), M3=S6 (0.8355). Selection uses validation only; TEST was not used for choosing winners.

## Evidence

See `all_results_by_fold.csv`, `aggregate_results.csv`, `validation_summary.csv`, `test_summary.csv` and `paired_mtl_comparison.csv`. The MTL strategy diagnostics are in `mtl_diagnostics.csv`.

## Limitations

This report compares multitask controllers and does not claim modality attribution. Upstream supervised feature provenance remains subject to the project data audit.
