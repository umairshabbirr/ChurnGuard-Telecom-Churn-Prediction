# Architecture and design decisions

## Class diagram

```mermaid
classDiagram
    direction TB
    class DataLoader {
        <<abstract>>
        #_path : str
        #_errors : list
        +errors() list
        +load() list~Subscriber~
        #_check_file() None
        #_build(rows) list~Subscriber~
    }
    class CSVLoader {
        +load() list~Subscriber~
    }
    class JSONLoader {
        +load() list~Subscriber~
    }
    class Subscriber {
        -__subscriber_id : str
        -__usage : UsageRecord
        -__complaint : ComplaintRecord
        -__label : str
        +subscriber_id() str
        +label(value) setter
        +to_dict() dict
    }
    class UsageRecord {
        -__call_drops : float
        -__tenure_months : float
        +call_drops(value) setter 0..500
        +tenure_months(value) setter 0..600
    }
    class ComplaintRecord {
        -__complaints : int
        +complaints(value) setter 0..50
    }
    class DataCleaner {
        -__ranges : dict
        +validate(df) DataFrame
        +impute_median(df, cols) DataFrame
        +group_summary(df) DataFrame
    }
    class ChurnModel {
        -__model : estimator
        -__threshold : float
        +check_subscriber(drops, tenure, complaints) str
        +fit(X, y) None
        +predict(X) list
        +evaluate(y, y_pred) dict
    }
    DataLoader <|-- CSVLoader : inherits
    DataLoader <|-- JSONLoader : inherits
    DataLoader ..> Subscriber : creates
    Subscriber *-- "1" UsageRecord : has
    Subscriber *-- "1" ComplaintRecord : has
    DataCleaner ..> Subscriber : cleans
    ChurnModel ..> Subscriber : classifies C/S
```

## Mapping the design to the dataset

The system was designed around dropped calls, complaints and region. The real dataset does not have those columns, so the closest available ones are used.

| Design field | Dataset column | Reason |
|---|---|---|
| Dropped calls per month | `numTechTickets` | Technical tickets are the closest sign of service faults |
| Complaints in the last 3 months | `numAdminTickets` | Administrative tickets |
| Months with the operator | `tenure` | Direct match |
| Region | `Contract` | No geographic column; contract type is a strong customer segment |

## Decisions

| Decision | Reason |
|---|---|
| Blank `TotalCharges` filled with 0 | All 11 blanks are customers with tenure 0, who have not been billed yet. The median (1,397.48) would be wrong |
| `class_weight="balanced"` in logistic regression | Missing a leaver is treated as more costly than an unneeded offer |
| Technical-ticket rule uses `> 0`, not `> 20` | Tickets range from 0 to 9, so the original dropped-call threshold would never fire |
| `check_subscriber()` keeps its original thresholds | It is the baseline from the original design. It catches only 5.1% of leavers here because its thresholds were made for dropped calls |
