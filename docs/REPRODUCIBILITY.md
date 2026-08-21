# Reproducibility

Recommended order:

1. Extract the independent Dataverse archive.
2. Inspect `00_README/REPRODUCTION_MAP.csv`.
3. Run `scripts/reproduce_all.py` with explicit data and output directories.
4. Compare the generated JSON summaries with `07_REPRODUCIBILITY/expected_output_manifest.csv`.

Fast verification checks frozen outputs without model retraining. Full computational reproduction uses the public source datasets and protocol files where computationally practical.
