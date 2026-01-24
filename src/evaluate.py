import pickle
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_recall_curve
import numpy as np
'''
scan the precision–recall curve
find the first threshold that achieves ≥80% recall
report the precision cost at that operating point
'''

def evaluate_model(model, X, y):
    probs = model.predict_proba(X)[:, 1]
    auc = roc_auc_score(y, probs)

    precision, recall, thresholds = precision_recall_curve(y, probs)
    return auc, precision, recall, thresholds

def main():
    X_val = pd.read_csv("data/X_val.csv")  # to ensure consistency
    y_val = pd.read_csv("data/y_val.csv").values.ravel()

    with open("models/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    X_val_scaled = scaler.transform(X_val)

    results = {}

    for name in ["logreg", "rf", "xgb"]:
        with open(f"models/{name}.pkl", "rb") as f:
            model = pickle.load(f)

        auc, precision, recall, thresholds = evaluate_model(
            model, X_val_scaled, y_val
        )

        results[name] = auc
        print(f"{name} ROC-AUC: {auc:.4f}")
    

        target_recall = 0.80  # business-driven choice
        valid_idxs = np.where(recall >= target_recall)[0]

        if len(valid_idxs) > 0:
            idx = valid_idxs[-1]
            chosen_threshold = thresholds[idx]
            print(
                f"{name} @ recall≈{recall[idx]:.2f}: "
                f"threshold={chosen_threshold:.4f}, "
                f"precision={precision[idx]:.4f}"
            )
        else:
            print(f"{name}: Could not reach {target_recall:.0%} recall")


if __name__ == "__main__":
    main()
