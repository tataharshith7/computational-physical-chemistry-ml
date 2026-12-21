import argparse
import joblib
import sklearn
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .config import PROCESSED, TABLES, SEED, TARGETS, ISOMER_FORMULA, make_dirs

def split_data(groups, formulas, mode):
    ix = np.arange(len(groups))
    if mode == "formula_holdout":
        test = ix[formulas == ISOMER_FORMULA]
        rest = ix[formulas != ISOMER_FORMULA]
        if not len(test):
            raise ValueError("C7H10O2 not in dataset")
        tr, va = next(GroupShuffleSplit(n_splits=1, test_size=.15, random_state=SEED)
                      .split(rest, groups=groups[rest]))
        train, val = rest[tr], rest[va]
    else:
        rest, test = next(GroupShuffleSplit(n_splits=1, test_size=.15, random_state=SEED)
                          .split(ix, groups=groups))
        tr, va = next(GroupShuffleSplit(n_splits=1, test_size=.15/.85, random_state=SEED)
                      .split(rest, groups=groups[rest]))
        train, val = rest[tr], rest[va]
    assert not set(groups[train]) & set(groups[val])
    assert not set(groups[train]) & set(groups[test])
    assert not set(groups[val]) & set(groups[test])
    return train, val, test

def metrics(y, pred):
    return {"mae": mean_absolute_error(y,pred),
            "rmse": np.sqrt(mean_squared_error(y,pred)),
            "r2": r2_score(y,pred) if len(y)>1 else np.nan}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["grouped","formula_holdout"], default="grouped")
    parser.add_argument("--forest", action="store_true")
    parser.add_argument("--max-train", type=int, help="Optional common training cap")
    args = parser.parse_args()
    if args.max_train is not None and args.max_train < 2:
        parser.error("--max-train must be at least 2")
    make_dirs()
    run = args.mode + (f"_cap{args.max_train}" if args.max_train else "") + ("_forest" if args.forest else "")
    output = TABLES.parent / "models" / run
    output.mkdir(parents=True, exist_ok=True)
    with np.load(PROCESSED / "features.npz") as features:
        ids, groups = features["ids"], features["groups"]
        comp, chem, phys = features["composition"], features["chemistry"], features["physics"]
    df = pd.read_csv(PROCESSED / "molecules.csv").set_index("qm9_id").loc[ids]
    if not df.index.is_unique or len(df) != len(ids) or df.formula.isna().any():
        raise ValueError("Check molecule IDs and formulas")
    for block in (comp, chem, phys, df[list(TARGETS)].to_numpy()):
        if len(block) != len(ids) or not np.isfinite(block).all():
            raise ValueError("Missing or invalid features or targets")
    train, val, test = split_data(groups, df.formula.to_numpy(), args.mode)
    if args.max_train and len(train) > args.max_train:
        train = np.sort(np.random.default_rng(SEED).choice(train, args.max_train, replace=False))
    split = np.full(len(ids), "unused", dtype=object)
    for name, indices in [("train", train), ("validation", val), ("test", test)]:
        split[indices] = name
    pd.DataFrame({"qm9_id": ids, "group": groups, "split": split}).to_csv(
        TABLES / f"splits_{run}.csv", index=False)
    matrices = {
        "composition": comp,
        "chemistry": np.column_stack([comp, chem]),
        "physics": np.column_stack([comp, phys]),
        "combined": np.column_stack([comp, chem, phys]),
    }
    scores, predictions = [], []
    for target, unit in TARGETS.items():
        y = df[target].to_numpy()
        for feature_set, X in matrices.items():
            models = {"ridge": make_pipeline(StandardScaler(), Ridge(alpha=10))}
            if feature_set == "composition":
                models["mean"] = DummyRegressor(strategy="mean")
            if args.forest:
                models["random_forest"] = RandomForestRegressor(
                    n_estimators=80, min_samples_leaf=3, max_features=.5,
                    max_depth=22, random_state=SEED, n_jobs=-1)
            for name, model in models.items():
                model.fit(X[train], y[train])
                joblib.dump(dict(estimator=model, target=target, unit=unit,
                                 feature_set=feature_set, sklearn_version=sklearn.__version__),
                            output / f"{target}_{feature_set}_{name}.joblib", compress=3)
                for partition, indices in [("validation",val),("test",test)]:
                    pred = model.predict(X[indices])
                    scores.append(dict(target=target, unit=unit, feature_set=feature_set,
                         model=name, partition=partition, subset="all", n=len(indices),
                         n_train=len(train), **metrics(y[indices], pred)))
                    iso = df.formula.to_numpy()[indices] == ISOMER_FORMULA
                    if iso.any():
                        scores.append(dict(target=target, unit=unit, feature_set=feature_set,
                            model=name, partition=partition, subset=ISOMER_FORMULA, n=int(iso.sum()),
                            n_train=len(train), **metrics(y[indices][iso], pred[iso])))
                    if partition == "test":
                        predictions.append(pd.DataFrame({
                            "qm9_id": ids[indices], "formula": df.formula.to_numpy()[indices],
                            "target": target, "unit": unit, "feature_set": feature_set,
                            "model": name, "reference": y[indices], "prediction": pred}))
                print(target, feature_set, name, flush=True)
    report = pd.DataFrame(scores)
    print(report.query("partition == 'validation' and subset == 'all'")[
        ["target","feature_set","model","mae","rmse","r2"]].to_string(index=False))
    report.to_csv(TABLES / f"baseline_metrics_{run}.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(
        TABLES / f"test_predictions_{run}.csv.gz", index=False, compression="gzip")
    print(f"Train/validation/test: {len(train)}/{len(val)}/{len(test)}")

if __name__ == "__main__":
    main()
