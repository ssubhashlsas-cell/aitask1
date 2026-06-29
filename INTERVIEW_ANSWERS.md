# Interview Questions — Answers

Answers to the 8 interview questions from the Task 1 brief, grounded in what this
project actually does.

### 1. What are the different types of missing data?
There are three classic mechanisms:
- **MCAR (Missing Completely At Random):** the missingness is unrelated to any
  value, observed or missing (e.g. a sensor randomly drops a reading). Dropping
  these rows does not bias the data.
- **MAR (Missing At Random):** missingness depends on *other observed* features
  but not the missing value itself (e.g. `Age` more often missing for a certain
  passenger class). Imputation conditioned on the related columns works well.
- **MNAR (Missing Not At Random):** missingness depends on the *unobserved* value
  itself (e.g. high earners declining to state income). This is the hardest case
  and the missingness itself can be informative — which is exactly why, for
  Titanic's `Cabin` (77 % missing), we kept a `HasCabin` flag instead of just
  discarding it.

### 2. How do you handle categorical variables?
Convert them into numbers the model can use:
- **Label / ordinal encoding** for binary or naturally ordered categories
  (here: `Sex → 0/1`).
- **One-hot encoding** for nominal categories with no order
  (here: `Embarked`, `Title`).
- For very high-cardinality columns, alternatives like **frequency**, **target**,
  or **embedding** encoding are used to avoid an explosion of columns.

### 3. What is the difference between normalization and standardization?
- **Normalization (Min-Max scaling):** rescales values into a fixed range,
  usually `[0, 1]`: `x' = (x − min) / (max − min)`. Sensitive to outliers; good
  for bounded data or models like neural nets / kNN.
- **Standardization (Z-score scaling):** centers to mean 0 and unit variance:
  `x' = (x − μ) / σ`. Not bounded to a range, less sensitive to outliers, and the
  default for many linear/SVM models. **This project uses standardization**
  (`StandardScaler`).

### 4. How do you detect outliers?
- **IQR method** (used here): flag points outside
  `[Q1 − 1.5·IQR, Q3 + 1.5·IQR]`. Robust and non-parametric.
- **Z-score:** flag points with `|z| > 3` (assumes roughly normal data).
- **Visualization:** boxplots (used here), histograms, scatter plots.
- **Model-based:** Isolation Forest, DBSCAN, Local Outlier Factor for
  multivariate outliers.

### 5. Why is preprocessing important in ML?
Models learn from the data they are given — *"garbage in, garbage out."*
Preprocessing removes noise (nulls, outliers), puts features on a comparable
scale (so distance/gradient-based models aren't dominated by large-magnitude
columns), and converts text into numbers. It directly improves accuracy,
training stability, and convergence speed, and prevents misleading results.

### 6. What is one-hot encoding vs label encoding?
- **Label encoding** maps each category to an integer (`red→0, green→1, blue→2`).
  Compact, but it invents a false *order/magnitude* the model may misread —
  safe only for binary or genuinely ordinal data.
- **One-hot encoding** creates a separate 0/1 column per category, so no false
  ordering is implied. Costs more columns (curse of dimensionality) and we use
  `drop_first=True` to avoid the redundant/collinear "dummy variable trap."

### 7. How do you handle data imbalance?
- **Resampling:** oversample the minority class (e.g. **SMOTE**) or undersample
  the majority class.
- **Class weights:** tell the model to penalize minority-class errors more
  (`class_weight='balanced'`).
- **Better metrics:** judge with precision/recall, F1, or ROC-AUC instead of raw
  accuracy (which is misleading when classes are skewed).
- Collect more data for the minority class when possible.

### 8. Can preprocessing affect model accuracy?
**Yes, significantly.** Proper imputation prevents crashes and bias; encoding
lets models use categorical signal; scaling is critical for distance- and
gradient-based algorithms (kNN, SVM, logistic regression, neural nets); and
sensible outlier handling stops extreme values from distorting the fit. The same
algorithm can swing from poor to strong performance purely based on how the data
was prepared.
