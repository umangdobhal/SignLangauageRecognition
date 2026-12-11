# Vision Pro Sign-Language ML Notebooks

This repository contains the machine-learning pipeline and evaluation results for
Vision Pro sign-language classification.

Run the notebooks in numerical order:

1. `1_preprocessing.ipynb` — filtering, gesture grouping, interpolation, head-relative coordinates, and resampling
2. `2_visualisation.ipynb` — optional class-balance and preprocessing sanity checks
3. `3_feature_extraction.ipynb` — basic and motion feature sets
4. `4_ml_development.ipynb` — XGBoost/LightGBM comparison with subject-level LOSO
5. `5_advanced_visualisation.ipynb` — confusion matrix and feature importance

## Evaluation

The best configuration was LightGBM with basic features:

- Accuracy: 0.807692
- Macro F1: 0.805821

The training unit is one gesture. The evaluation unit is one held-out subject.
Warm-up rows and rows not marked for use are excluded before preprocessing.

## Reproducing the pipeline

The raw CSV files and derived motion caches are not included. Place the session
CSVs in a `data/` directory at the repository root, then run notebooks 1 through 3.
Set `RUN_TRAINING = True` in notebook 4 to rerun LOSO training. The repository
includes the saved evaluation tables, model, and model-specific figures for direct
inspection.
