# ChurnGuard: Telecom Customer-Churn Prediction

[![tests](https://github.com/umairshabbirr/ChurnGuard-Telecom-Churn-Prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/umairshabbirr/ChurnGuard-Telecom-Churn-Prediction/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white)

An end-to-end machine learning pipeline that finds which telecom customers are likely to leave, so a retention team knows whom to contact first.

**Result: on 1,409 unseen customers, the chosen model catches 86% of those who left (322 of 374), with a ROC-AUC of 0.926.**

➡️ **[See the full walkthrough with charts and results in the notebook](ChurnGuard.ipynb)**

## The problem

In this dataset of 7,043 customers, 26.5% left. Missing a customer who is about to leave is assumed to cost more than offering a discount to one who would have stayed, so the model is chosen for the leavers it catches, not for accuracy alone.

## Results

Every method was tested on the same held-out 20% of customers (1,409, of whom 374 left).

| Method | Accuracy | Leavers caught (recall) | Precision | Leavers missed | Unneeded offers | ROC-AUC |
|---|---|---|---|---|---|---|
| Rule: any technical ticket | 79.7% | 34.8% | 75.6% | 244 | 42 | – |
| Rule: tenure under 12 months | 72.5% | 55.9% | 48.5% | 165 | 222 | – |
| Decision tree (depth 5) | **84.7%** | 60.2% | **77.1%** | 149 | 67 | 0.909 |
| **Logistic regression (chosen)** | 83.1% | **86.1%** | 63.4% | **52** | 186 | **0.926** |

**Why not the most accurate model?** The decision tree is 1.6 points more accurate but misses almost three times as many leavers (149 against 52). The price of logistic regression is more unneeded offers (186 against 67).

The output is a ranked list with a risk band for each customer. On the test set, the bands separate customers clearly:

| Risk band | Customers | Actually left |
|---|---|---|
| High | 355 | 73.5% |
| Medium | 250 | 34.4% |
| Low | 804 | 3.4% |

## What drives churn

- **Technical problems:** 69.4% of customers with at least one technical ticket left, against 19.7% of those with none.
- **Contract type:** 42.7% of month-to-month customers left, against 2.8% on two-year contracts.
- **Being new:** customers who left had stayed 18 months on average, against 38 for those who remained.

| Churn by contract | Tenure, charges and tickets |
|---|---|
| ![Churn rate by contract type](docs/images/04_churn_by_contract.png) | ![Distributions of tenure, monthly charges and technical tickets](docs/images/01_distributions.png) |

![Confusion matrices for the five methods](docs/images/06_confusion_matrices.png)

These are associations in the data, not proof of cause.

## How it works

```mermaid
flowchart LR
    L[Load] --> V[Validate] --> C[Clean] --> A[Analyse] --> Z[Visualise] --> M[Model] --> R[Ranked churn report]
    L -.-> E[(Error log)]
    V -.-> E
    C -.-> E
```

- **Data cleaning:** 11 blank `TotalCharges` values belong to brand-new customers, so they are filled with 0 instead of the median.
- **Modelling:** scikit-learn pipelines (scaling and one-hot encoding), a stratified 80/20 split and balanced class weights.
- **Robust loading:** bad rows, duplicate IDs and malformed JSON are logged and skipped, not fatal.
- **Testing:** 10 tests cover hand-worked calculations, boundary values and file errors, and run on every push.

Class diagram and design decisions: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

## Run it

```bash
git clone https://github.com/umairshabbirr/ChurnGuard-Telecom-Churn-Prediction.git
cd ChurnGuard-Telecom-Churn-Prediction
pip install -r requirements.txt

python -m pytest     # tests; no dataset needed
python main.py       # full pipeline; results go to outputs/
```

The full pipeline needs the dataset, which is not included here. See [data/README.md](data/README.md).

## Project structure

```
churnguard/          Python package
  loaders.py         CSV and JSON loaders with error logging
  models.py          Validated domain classes
  cleaning.py        Validation, imputation, summaries
  telco.py           Audit and cleaning of the real dataset
  rules.py           Rule-based baselines
  churn_model.py     Estimator and threshold wrapper
  ml.py              Training, comparison, ranked report
  evaluation.py      Accuracy and business errors
  viz.py             Charts
tests/               Automated tests
main.py              Runs the whole pipeline
ChurnGuard.ipynb     Walkthrough with results
docs/                Architecture and images
```

## Limitations and next steps

- The dataset has no dates, so it cannot show whether tickets came well before a customer left. The scores may be optimistic for real-time use.
- Results come from one train/test split, and the models were compared on that same test set. Cross-validation is the next step.
- The decision threshold is the default 0.5. Real costs for a lost customer and an offer would allow it to be tuned.

## Skills shown

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · data cleaning · exploratory data analysis · classification · model evaluation · object-oriented design · pytest · GitHub Actions

## Team and credits

University group project for *Programming for Artificial Intelligence*, BS Artificial Intelligence, The University of Faisalabad.

- **Umair Shabbir** ([@umairshabbirr](https://github.com/umairshabbirr)): development, covering the pipeline, models, charts and tests
- **Yasir:** dataset research
- **Ahmad Ali:** project report and documentation

An AI coding assistant helped draft parts of the code and documentation.

## License

Code is released under the [MIT License](LICENSE). The dataset is not included and has its own terms.
