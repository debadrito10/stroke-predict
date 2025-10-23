import argparse, json, os
import numpy as np
import pandas as pd
from joblib import load

def load_artifacts(dirpath="artifacts"):
    prep = load(os.path.join(dirpath, "preprocessor.pkl"))
    model = load(os.path.join(dirpath, "model.pkl"))
    thr = 0.5
    mj = os.path.join(dirpath, "metrics.json")
    if os.path.exists(mj):
        with open(mj, "r") as f:
            metrics = json.load(f)
            thr = metrics.get("chosen_threshold", 0.5)
    return prep, model, thr

def main(input_csv, output_csv, artifacts_dir):
    prep, model, thr = load_artifacts(artifacts_dir)
    df = pd.read_csv(input_csv)
    ids = df["id"] if "id" in df.columns else np.arange(len(df))
    if "stroke" in df.columns:
        df = df.drop(columns=["stroke"])
    X = prep.transform(df)
    prob = model.predict_proba(X)[:, 1]
    pred = (prob >= thr).astype(int)
    out = pd.DataFrame({"id": ids, "stroke_probability": prob, "stroke_pred": pred})
    out.to_csv(output_csv, index=False)
    print(f"Wrote {output_csv} (threshold={thr:.2f})")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_csv", type=str, required=True)
    ap.add_argument("--output_csv", type=str, default="predictions.csv")
    ap.add_argument("--artifacts_dir", type=str, default="artifacts")
    args = ap.parse_args()
    main(args.input_csv, args.output_csv, args.artifacts_dir)
