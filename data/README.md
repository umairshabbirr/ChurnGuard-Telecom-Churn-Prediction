# Data

| File | Purpose |
|---|---|
| `sample_subscribers.csv` | 12-row made-up sample used by the tests |
| `sample_malformed.jsonl` | Made-up sample with a broken line, used to test error handling |

## Getting the real dataset

The customer dataset is not redistributed here because its licence is not clearly stated.

It is the [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) sample data, in a version with two extra columns, `numAdminTickets` and `numTechTickets`. That version is used in the [PwC Switzerland Power BI job simulation](https://www.theforage.com/simulations/pwc-ch/power-bi-cqxg) on Forage.

1. Get the churn dataset from the Forage simulation.
2. Save it in this folder as `Telecom Churn Rate Dataset.xlsx`.
3. Run `python main.py` from the repository root.

The plain Kaggle file does not have the two ticket columns, so the pipeline will not run on it unchanged.

Expected shape: 7,043 rows and 23 columns.
