# Credit Card Fraud Detection

I took up this project to challenge myself with a real-world, highly imbalanced machine learning problem. Unlike typical balanced datasets, fraud detection demands careful handling of rare classes, choosing the right metrics, and tuning models for reliability rather than just accuracy.
Working on this helped me deepen my understanding of model evaluation, data preprocessing, and imbalanced classification techniques.

# What I Did

* Performed basic EDA to understand distribution, correlations, and class imbalance
* Created a stratified Train/Validation/Test split: 70% / 10% / 20%
* Scaled the Amount feature using RobustScaler
* Trained multiple ML models
* Tuned hyperparameters using GridSearchCV and RandomizedSearchCV
* Focused on PR-AUC (Average Precision) since accuracy/ROC can be misleading in imbalanced cases
* Extracted feature importance for interpretability

# Models I Trained

* Logistic Regression – baseline model
* Random Forest Classifier
* XGBoost Classifier
* CatBoost Classifier

Hyperparameter tuning was done using both GridSearchCV and RandomizedSearchCV with StratifiedKFold.

# Baseline Validation Results

**Model - Precision - Recall - F1** (In the order, for +ve Class, i.e, **Fraud**)

LR - 0.70 - 0.76 - 0.73

RFC - 0.93 - 0.84 - 0.88 (Good)

XGB - 0.87 - 0.79 - 0.82

CB - 0.94 - 0.81 - 0.87 (Good)

# After Hyperparameter Tuning - **On Test Set**

**Model - Precision - Recall - F1** (In the order, for +ve Class, i.e, **Fraud**)

LR - 0.06 - 0.92 - 0.11 (**Rejected**)

RFC - 0.95 - 0.76 - 0.84

XGB - 0.96 - 0.83 - 0.89 (**Best**)

CB - 0.94 - 0.83 - 0.88

These models were optimized using `scoring="average_precision"`.

* Logistic Regression → (Insert your tuned score)
* Random Forest → (Best score if applicable)
* XGBoost → (Insert tuned score)
* CatBoost → (Insert tuned score)

# Final Results - PR-AUC Score

* Random Forest Classifier: **0.8347265653396908**
* XG Boost Classifier: **0.8471026636131818**
* Cat Boost Classifier: **0.8471356193169294**

# Dataset

Used the Kaggle "Credit Card Fraud Detection" dataset: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

### The dataset is not included in this repository (150MB+).
### Please place creditcard.csv inside a data/ folder after downloading from Kaggle.

# Exported Model

The final trained model is saved as: `xgb-best.pkl`

You can load it using:

pickle.load(open("models/xgb-best.pkl", "rb"))

# Environment

The complete conda environment used in this project is exported as: `environment.yml`
