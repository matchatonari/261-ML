"""Check leakage boundaries, unseen categories, and saved experiment metrics."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from modules.tabular_experiments import download_data, make_pipeline, prepare_data, scores


def main():
    root = Path(__file__).resolve().parent
    raw, _ = download_data(root / "data/tabular")
    df, _ = prepare_data(raw)
    train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df.Churn)
    X = train.drop(columns=["CustomerID", "Churn"])
    pipe = make_pipeline(X).fit(X, train.Churn)
    num = pipe.named_steps["preprocessor"].named_transformers_["numeric"]
    numeric_cols = pipe.named_steps["preprocessor"].transformers_[0][2]
    np.testing.assert_allclose(
        num.named_steps["impute"].statistics_, X[numeric_cols].median().to_numpy()
    )
    probe = test.drop(columns=["CustomerID", "Churn"]).iloc[:2].copy()
    probe["Gender"] = "unseen_category"
    for col in numeric_cols:
        probe[col] = np.nan
    assert np.isfinite(pipe.predict_proba(probe)).all()
    expected_test = test.set_index("CustomerID").Churn
    out = root / "reports/tabular"
    metrics = pd.read_csv(out / "test_results.csv")
    for row in metrics.itertuples():
        pred = pd.read_csv(out / f"predictions_{row.model}.csv")
        np.testing.assert_array_equal(pred.CustomerID.to_numpy(), test.CustomerID.to_numpy())
        np.testing.assert_array_equal(
            pred.actual.to_numpy(), expected_test.loc[pred.CustomerID].to_numpy()
        )
        actual = scores(pred.actual, pred.prediction, pred.score)
        for name, value in actual.items():
            np.testing.assert_allclose(value, getattr(row, name))
    for split in ["train", "test"]:
        f = root / "features/tabular"
        x, y, ids = [
            np.load(f / name)
            for name in [f"X_{split}.npy", f"y_{split}.npy", f"customer_ids_{split}.npy"]
        ]
        assert len(x) == len(y) == len(ids) and np.isfinite(x).all()
        expected = train if split == "train" else test
        np.testing.assert_array_equal(ids, expected.CustomerID.to_numpy())
        np.testing.assert_array_equal(y, expected.Churn.to_numpy())
    assert not set(np.load(root / "features/tabular/customer_ids_train.npy")) & set(
        np.load(root / "features/tabular/customer_ids_test.npy")
    )
    print(
        "PASS: train-only imputation, unknown/missing inputs, saved metrics, feature alignment, disjoint IDs"
    )


if __name__ == "__main__":
    main()
