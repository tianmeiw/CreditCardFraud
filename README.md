## Credit Card Fraud Detection (MLE Pipeline)

### Problem Statement
Detect fraudulent credit card transactions from highly imbalanced tabular data.

### Data
Public Kaggle dataset with ~284k transactions and ~0.17% fraud rate.

### Modeling Approach
- Baseline: Logistic Regression (interpretable, fast)
- Tree-based models: Random Forest, XGBoost
- Standardized features and stratified train/validation split

### Evaluation & Tradeoffs
Models were evaluated using ROC-AUC and precision–recall tradeoffs.
Because fraud detection prioritizes recall, thresholds were tuned to achieve ~80% recall.

| Model | ROC-AUC | Recall | Threshold | Precision |
|-------|---------|------------------------|-----------|
| Logistic Regression | 0.9721 | 0.81 | 1.0000 | 0.8316 |
| Random Forest | 0.9529 | 0.81 | 0.4000 | 0.9518 |
| XGBoost | 0.9755 | 0.81 | 0.9380 | 0.7745 |

Interpretation:
XGBoost achieved the highest ROC-AUC, indicating the strongest overall ranking performance. Random Forest attained higher precision at the fixed recall point, though with less calibrated probabilities. Logistic regression performed competitively, highlighting the effectiveness of linear models on PCA-transformed features. XGBoost is the preferred model for production.

### Production Considerations
- Threshold selection based on business cost of false negatives
- Monitoring for data drift and class imbalance
- Periodic retraining as transaction patterns evolve

### Limitations & Next Steps
- No real-time latency benchmarking
- No fairness analysis
- No feature reconstruction from anonymized PCA features
