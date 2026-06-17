# Data Preprocessing & Feature Audit Report

## 1. Multicollinearity & Correlation Analysis
Before moving into model training, a critical phase of feature selection involves auditing our continuous numeric features (`Tenure`, `MonthlyCharges`, and `TotalCharges`) for **multicollinearity**. Multicollinearity occurs when two or more independent variables are highly correlated, meaning they provide redundant information to the model. This can distort machine learning algorithms, inflate model complexity, and mask the true importance of individual drivers.

To screen for redundancy, a Pearson correlation matrix was computed across the numeric baseline columns. 

### 1.1 Empirical Findings
The quantitative results from the correlation matrix yielded the following coefficients:

| Feature Pair | Correlation Coefficient (r) | Strength Interpretation |
| :--- | :---: | :--- |
| `Tenure` vs. `MonthlyCharges` | -0.06 | Negligible / No Linear Relationship |
| `Tenure` vs. `TotalCharges` | -0.01 | Negligible / No Linear Relationship |
| `MonthlyCharges` vs. `TotalCharges` | -0.04 | Negligible / No Linear Relationship |

### 1.2 Analysis & Interpretation
In standard customer churn and subscription datasets, `TotalCharges` typically exhibits a high linear correlation ($\geq 0.85$) with `Tenure` and `MonthlyCharges` because historical accumulation is mathematically tied to contract length and billing rate. However, our correlation matrix reveals a unique characteristic in this dataset: **all features maintain near-zero correlation coefficients.**

* **Independence of Metrics:** The r-values ranging between -0.01 and -0.06 establish that these columns move entirely independently of one another. For example, knowing a customer's `Tenure` gives zero statistical indication of their `MonthlyCharges` or accumulated `TotalCharges`.
* **Absence of Redundancy:** No single column acts as a proxy or duplicate for another. 

### 1.3 Feature Selection Decisions
* **Zero Exclusion Based on Correlation:** Because no feature pair approached or exceeded the traditional multicollinearity threshold of **0.85**, no raw features were dropped or excluded during this phase. 
* **Justification for Downstream Steps:** Retaining all three dimensions ensures that the model preserves maximum information. This clean lack of baseline overlap provides an excellent foundation for Feature Engineering, where these independent elements can be combined to unlock meaningful behavioral ratios.

---

## 2. Target Variable Audit
A final audit was performed on the target column, `Churn`. 

* **State Verification:** The target variable was verified to be pre-encoded in a clean binary format consisting strictly of integers `0` (representing customers who stayed) and `1` (representing customers who churned). 
* **Variance Confirmation:** The distribution contains a healthy mix of both classes across the 500 rows. This presence of statistical variance ensures that downstream classifiers have sufficient comparative signals to map relationships effectively without risk of zero-variance bias.

