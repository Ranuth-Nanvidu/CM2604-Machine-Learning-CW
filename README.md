# Telco Customer Churn Prediction

![Last Commit](https://img.shields.io/github/last-commit/Ranuth-Nanvidu/CM2604-Machine-Learning-CW?style=for-the-badge&logo=github&logoColor=white)

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![uv](https://img.shields.io/badge/Managed%20with-uv-6F42C1?style=for-the-badge&logo=uv&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9%2B-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Jupyter](https://img.shields.io/badge/JupyterLab-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-3.x-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-8CAAE6?style=for-the-badge&logo=scipy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=plotly&logoColor=white)
![seaborn](https://img.shields.io/badge/seaborn-4C72B0?style=for-the-badge&logo=python&logoColor=white)

Predicting whether a telecom customer will leave (churn) using **K-Nearest Neighbours**, **Logistic Regression** and **Random Forest**, with exploratory data analysis, preprocessing, hyperparameter tuning, model comparison and an ethics and fairness review.

Coursework for **CM2604 Machine Learning** (Part 01, Individual Assignment), BSc (Hons) Artificial Intelligence and Data Science, Informatics Institute of Technology (IIT), in collaboration with Robert Gordon University (RGU), Aberdeen.

---

## Dataset

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (IBM sample data, via Kaggle)

- 7,043 customers, 21 columns: 19 features, a customer ID and the target (`Churn`)
- **Target:** `Churn` (Yes / No), imbalanced at **26.5% churn** (1,869) vs 73.5% stayed (5,174)
- **Features:** demographics (gender, senior citizen, partner, dependents), account details (tenure, contract, billing, payment method, charges) and subscribed services (phone, internet, security, support, streaming)

---

## Repository structure

```
.
├── data/
│   ├── raw/                    # original Kaggle CSV
│   └── processed/              # cleaned data and the train/test split
├── figures/                    # plots saved by the notebooks
├── notebooks/
│   ├── 01_eda.ipynb            # exploratory data analysis (Task 1)
│   ├── 02_preprocessing.ipynb  # cleaning and train/test split (Task 2.I)
│   └── 03_modelling.ipynb      # tuning, comparison, evaluation (Task 2.II) and fairness checks (Task 3)
├── src/
│   └── cm2604_ml_cw/
│       ├── __init__.py
│       ├── preprocessing.py    # encode(): one-hot encoding + optional scaling
│       └── evaluation.py       # CV setup, metrics, result tables, plots
├── pyproject.toml
└── README.md
```

---

## Getting started

The project uses [uv](https://docs.astral.sh/uv/) to manage the environment.

```bash
# 1. Clone the repository
git clone https://github.com/Ranuth-Nanvidu/CM2604-Machine-Learning-CW.git
cd CM2604-Machine-Learning-CW

# 2. Create the environment and install dependencies
uv sync

# 3. Start Jupyter
uv run jupyter lab
```

The raw Kaggle CSV is already included in `data/raw/`. Run the notebooks **in order**:

1. `01_eda.ipynb`
2. `02_preprocessing.ipynb` (creates `data/processed/train.csv` and `test.csv`)
3. `03_modelling.ipynb`

All random processes use a fixed `random_state` (`20080227`), so results are reproducible.

**Main libraries:** pandas, NumPy, SciPy, Matplotlib, seaborn, scikit-learn

---

## Workflow

```mermaid
flowchart LR
    A["Raw Kaggle CSV<br/>7,043 customers"] --> B["01 EDA<br/>quality checks, plots,<br/>correlation analysis"]
    A --> C["02 Preprocessing<br/>cleaning, target encoding,<br/>stratified 80/20 split"]
    C --> D[("train.csv<br/>5,634 rows")]
    C --> E[("test.csv<br/>1,409 rows")]
    D --> F["encode()<br/>one-hot + scaling<br/>(fit on train only)"]
    F --> G["GridSearchCV<br/>stratified 5-fold CV<br/>scoring: F1"]
    G --> H["KNN"]
    G --> I["Logistic Regression"]
    G --> J["Random Forest"]
    H & I & J --> K["Final evaluation<br/>on test set"]
    E --> K
```

### 1. Exploratory data analysis (`01_eda.ipynb`)

- Data quality checks: types, missing values, duplicates
- Class balance, distributions of numerical features, churn rate per category
- Feature interactions (tenure × contract, contract × internet service, number of add-on services)
- Correlation analysis

### 2. Preprocessing (`02_preprocessing.ipynb`)

- `TotalCharges` converted to numeric. Its 11 blank values all belong to customers with `tenure = 0` (never billed), so they are set to 0
- `customerID` dropped; `SeniorCitizen` mapped from 0/1 to Yes/No; `Churn` encoded as 1/0
- Duplicate, outlier and redundant-category checks (22 duplicate feature rows kept as distinct customers; no outliers by the IQR rule)
- Stratified 80/20 train/test split (5,634 / 1,409 customers)

### 3. Modelling (`03_modelling.ipynb`, Task 2.II)

- **Encoding and scaling** with `src/cm2604_ml_cw/preprocessing.py`, fitted on the training set only:
  - one-hot encoding for all models (19 features become 40)
  - standard scaling for KNN and Logistic Regression only; Random Forest does not need it
- **Class imbalance:** `class_weight="balanced"` for Logistic Regression and Random Forest, compared against no weighting
- **Hyperparameter tuning:** `GridSearchCV` with stratified 5-fold cross-validation on the training set, optimising **F1 for the churn class**
- **Final evaluation:** a single run on the held-out test set, compared with a majority-class baseline

---

## Results

Test-set performance of the tuned models (churn = positive class):

| Model | Best hyperparameters | CV F1 | Test F1 | Test recall | Test precision | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|---|---|---|---|
| **Random Forest** | 200 trees, no depth limit, min leaf 10, log2, balanced | **0.636** | **0.646** | 0.791 | 0.545 | **0.858** | **0.669** |
| Logistic Regression | C = 1, L2, balanced | 0.625 | 0.639 | **0.813** | 0.527 | 0.856 | 0.666 |
| K-Nearest Neighbours | k = 81, uniform, Manhattan | 0.596 | 0.612 | 0.602 | **0.623** | 0.851 | 0.639 |
| Baseline (majority class) | – | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 | 0.265 |

### Exploratory data analysis

<p align="center">
  <img src="figures/01_churn_distribution.png" width="32%" alt="Churn class distribution">
  <img src="figures/04_tenure_interactions.png" width="64%" alt="Churn rate by tenure and contract">
</p>

### Model comparison

![Test-set metric comparison](figures/M05_test_metric_comparison.png)

![Confusion matrices](figures/M06_confusion_matrices.png)

### Key findings

- **Accuracy is misleading on this data.** Always predicting "no churn" scores 73.5% accuracy but catches no churners. Among the tuned models, KNN has the highest accuracy (0.798) but catches the fewest churners, so models were compared on F1, recall and AUC.
- **Class weighting mattered most.** `class_weight="balanced"` raised recall by 0.26 (LR) and 0.27 (RF) and improved F1 by 0.032 and 0.056, while ROC-AUC stayed almost unchanged. KNN cannot use class weights, so its recall stays lower (0.60).
- **Tuning controlled overfitting.** Random Forest needed a minimum leaf size of 10 (train/CV gap 0.051), and KNN needed a large k (gap 0.013 at k = 81, while `weights="distance"` overfit badly). Logistic Regression barely overfits at any setting (gap 0.004).
- **The ranking is the same in CV and on the test set: Random Forest > Logistic Regression > KNN**, although RF and LR are within the fold-to-fold variation of each other.
- **The models make different kinds of errors.** Random Forest catches **296 of 374** churners with 247 false alarms, Logistic Regression catches 304 with 273 false alarms, and KNN catches only 225 with 136 false alarms.
- **The models generalise well.** Test F1 is 0.010–0.017 *higher* than CV F1 for all three models.

**Recommended model: Random Forest.** It has the best F1 in cross-validation and the best F1, ROC-AUC and PR-AUC on the test set. **Logistic Regression** is a close, simpler and more interpretable alternative when explainability matters more than a small gain in performance.

### Limitations

- The gap between Random Forest and Logistic Regression is small relative to CV variability, so another split could reverse their ranking.
- This test split appears slightly easier than the CV folds; the CV scores are the more conservative estimate.
- All models use the default 0.5 decision threshold; a business could move it depending on the cost of its retention actions.
- The dataset is a single snapshot, so a deployed model would need monitoring and periodic retraining.

---

## Author

**Ranuth Nanvidu** [(@Ranuth-Nanvidu)](https://github.com/Ranuth-Nanvidu),

BSc (Hons) Artificial Intelligence and Data Science, IIT / Robert Gordon University.