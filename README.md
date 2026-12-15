# Predicting Loan Defaults

**Team:** William Erne, Sam Bianco · Miami University MSBA (ISA 591)
**Tools:** Python, pandas, scikit-learn, XGBoost, imbalanced-learn, seaborn

## Business Problem
Lenders lose money when borrowers default. Using information available at the time
of application, can we flag which loans are likely to be charged off, so a lender can
price or decline risky loans before they're issued?

## Data
- About 316,000 completed consumer loans (Fully Paid or Charged Off), with loan terms,
  borrower income, credit history, FICO score, and loan purpose
- **Target:** default (1 = Charged Off); about 20% of loans defaulted

## Approach
**Data preparation (EDA notebook)**
- Handled missing values, including a flag for borrowers with no delinquency history
- Capped outliers at the 1st and 99th percentiles; log- and square-root-transformed
  skewed variables; turned mostly-zero counts into binary flags
- Engineered features such as credit history length and loan-to-income ratio, and
  dropped highly correlated predictors (r > 0.8)
- Tested PCA (it needed 57 of 75 components for 90% of the variance, so we kept the
  original features)
- Made a stratified 70/30 train/test split, then compared SMOTE oversampling with
  random undersampling to handle the class imbalance

**Modeling (modeling notebook)**
- Tuned seven model families with 3-fold grid search: decision tree, bagging, random
  forest, gradient boosting, XGBoost, logistic regression, and a neural network
- Trained each on both the original and undersampled data
- Chose each model's classification threshold with Youden's J on cross-validated
  training predictions, so the test set was never used for tuning

## Results
- **Champion: XGBoost (undersampled):** F1 of 0.437, AUC of 0.723, catching 64.5% of
  defaults with 33.1% precision
- **Threshold tuning mattered most:** models trained on the original data scored an
  F1 near 0 at the default 0.5 cutoff, but about 0.43 once the threshold was lowered
  to about 0.20
- **Undersampling's main benefit was speed:** after threshold tuning, original and
  undersampled models performed almost the same, but undersampling trained 61% faster
- **Logistic regression came within 0.006 F1 of XGBoost** and is much easier to
  explain to stakeholders
- All models scored between 0.69 and 0.73 AUC, which suggests the application data
  itself limits how well defaults can be predicted

## Files
- `ISA_591_Project_EDA.ipynb`: cleaning, transformations, feature engineering,
  class-balancing comparison
- `ISA591_Modeling.ipynb`: grid search, model comparison, threshold tuning, champion
  model export
- `ISA_591_Modeling_Report.pdf`: model results and champion selection
