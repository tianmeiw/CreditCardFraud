import pandas as pd
from sklearn.metrics import roc_auc_score, precision_recall_curve

def load_data(path):
    df = pd.read_csv(path)
    X = df.drop(columns=["Class"])
    y = df["Class"]
    return X, y

def compute_metrics(model, X, y):
    probs = model.predict_proba(X)[:, 1]
    auc = roc_auc_score(y, probs)
    precision, recall, thresholds = precision_recall_curve(y, probs)
    return auc, precision, recall, thresholds
