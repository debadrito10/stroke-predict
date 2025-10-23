import argparse, json, os
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

RANDOM_STATE = 42

def compute_scale_pos_weight(y):
    neg = (y == 0).sum()
    pos = (y == 1).sum()
    return max(1.0, neg / max(1, pos))

def pick_best_threshold(y_true, y_prob, metric="accuracy"):
    thresholds = np.linspace(0.05, 0.95, 19)
    best_t, best_m = 0.5, -1
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        m = accuracy_score(y_true, y_pred) if metric == "accuracy" else f1_score(y_true, y_pred, zero_division=0)
        if m > best_m:
            best_m, best_t = m, t
    return best_t, best_m

def main(csv_path, target="stroke", out_dir="artifacts"):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(csv_path)

    if "id" in df.columns:
        df = df.drop(columns=["id"])
    df = df.dropna(subset=[target])

    y = df[target].astype(int).values
    X = df.drop(columns=[target])

    numeric_cols = X.select_dtypes(include=["int64","float64","int32","float32"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, numeric_cols),
        ("cat", categorical_pipe, categorical_cols)
    ])

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    spw = compute_scale_pos_weight(y_train)

    xgb = XGBClassifier(
        random_state=RANDOM_STATE,
        tree_method="hist",
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        scale_pos_weight=spw,
        eval_metric="logloss"
    )

    pipe = Pipeline([
        ("prep", preprocessor),
        ("clf", xgb)
    ])

    param_grid = {
        "clf__max_depth": [3,4,5],
        "clf__n_estimators": [200,300,500],
        "clf__learning_rate": [0.05,0.1],
        "clf__subsample": [0.8,0.9,1.0],
        "clf__colsample_bytree": [0.8,0.9,1.0],
    }

    grid = GridSearchCV(
        pipe, param_grid=param_grid,
        scoring="roc_auc", cv=3, n_jobs=-1, verbose=0
    )
    grid.fit(X_train, y_train)

    best = grid.best_estimator_
    val_prob = best.predict_proba(X_val)[:, 1]
    val_auc = roc_auc_score(y_val, val_prob)
    thr, _ = pick_best_threshold(y_val, val_prob, metric="accuracy")
    y_val_pred = (val_prob >= thr).astype(int)

    val_acc = accuracy_score(y_val, y_val_pred)
    val_f1 = f1_score(y_val, y_val_pred, zero_division=0)

    print(f"[GridSearch] Best params: {grid.best_params_}")
    print(f"[Validation] AUC: {val_auc:.4f} | Acc@{thr:.2f}: {val_acc:.4f} | F1(+class): {val_f1:.4f}")
    print("[Confusion Matrix]\n", confusion_matrix(y_val, y_val_pred))
    print("[Classification Report]\n", classification_report(y_val, y_val_pred, digits=4))

    dump(best.named_steps["prep"], os.path.join(out_dir, "preprocessor.pkl"))
    dump(best.named_steps["clf"], os.path.join(out_dir, "model.pkl"))
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump({
            "val_auc": float(val_auc),
            "val_accuracy": float(val_acc),
            "val_f1_positive": float(val_f1),
            "chosen_threshold": float(thr),
            "best_params": grid.best_params_
        }, f, indent=2)

    print(f"Saved to {out_dir}/preprocessor.pkl and {out_dir}/model.pkl (threshold={thr:.2f})")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=str, default="data/stroke-data.csv")
    ap.add_argument("--target", type=str, default="stroke")
    ap.add_argument("--out", type=str, default="artifacts")
    args = ap.parse_args()
    main(args.csv, args.target, args.out)
