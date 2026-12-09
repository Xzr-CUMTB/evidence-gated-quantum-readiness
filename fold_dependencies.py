"""Count training and evaluation ID overlap across the two alarm-model stages."""

from pathlib import Path
import argparse
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
out = parser.parse_args().output
out.mkdir(parents=True, exist_ok=True)
i = Path(__file__).resolve().parent / "inputs"
f = pd.read_csv(i / "STEP5A_EXPERIMENT_SPLITS.csv")
c = pd.read_csv(i / "NESTED_GROUPED_SPLITS.csv")
rows = []
for fold, outer in c.query("split=='outer_test'").groupby("outer_fold"):
    ids = set(outer.experiment_id)
    for k, g in f.groupby("fold"):
        train = set(g.query("split=='train'").experiment_id)
        test = set(g.query("split=='test'").experiment_id)
        rows.append(
            [
                fold,
                k,
                len(ids),
                len(ids & test),
                len(ids & train),
                len(ids - set(test) - train),
            ]
        )
pd.DataFrame(
    rows,
    columns=[
        "controller_fold",
        "feature_fold",
        "controller_test_n",
        "controller_test_in_feature_test",
        "controller_test_in_feature_train",
        "controller_test_in_other_feature_roles",
    ],
).to_csv(out / "T2_fold_dependencies.csv", index=False)
