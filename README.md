# Task 1 — Data Cleaning & Preprocessing

**AI & ML Internship**

> **Objective:** Learn how to clean and prepare raw data for Machine Learning.
> **Tools:** Python, Pandas, NumPy, Matplotlib, Seaborn, scikit-learn.
> **Dataset:** [Titanic dataset](https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv) (891 passengers × 12 columns).

This repository takes the **raw Titanic dataset** and turns it into a clean,
fully numerical, scaled, ML-ready table — implementing every step from the task
guide end-to-end in a single reproducible script.

---

## 🚀 Quick start

```bash
# 1. install dependencies
pip install -r requirements.txt

# 2. run the full pipeline (regenerates everything in outputs/)
python src/preprocess_titanic.py
```

Running the script prints a step-by-step log and writes all figures, the cleaned
CSV, and a text report into `outputs/`.

---

## 📁 Project structure

```
aitask1/
├── data/
│   └── titanic.csv                  # raw input dataset
├── src/
│   └── preprocess_titanic.py        # the full preprocessing pipeline
├── outputs/                         # generated artifacts (figures + cleaned data)
│   ├── 01_missing_values.png
│   ├── 02_boxplots_before_outlier_removal.png
│   ├── 03_boxplots_after_outlier_removal.png
│   ├── 04_scaling_before_after.png
│   ├── 05_correlation_heatmap.png
│   ├── titanic_cleaned.csv          # final ML-ready dataset
│   └── preprocessing_report.txt     # text log of the run
├── INTERVIEW_ANSWERS.md             # answers to the 8 interview questions
├── requirements.txt
└── README.md
```

---

## 🔧 What the pipeline does (step by step)

The task asked for 5 steps. Here is how each is implemented in
[`src/preprocess_titanic.py`](src/preprocess_titanic.py):

### 1. Import the dataset & explore basic info
Load with Pandas, then inspect **shape, data types, summary statistics, and the
null count per column**. The missing-value pattern is visualized as a heatmap.

| Column   | Missing | %      | Action taken                  |
|----------|--------:|-------:|-------------------------------|
| Age      | 177     | 19.9 % | median imputation             |
| Cabin    | 687     | 77.1 % | too sparse → `HasCabin` flag  |
| Embarked | 2       | 0.2 %  | mode imputation               |

![Missing values](outputs/01_missing_values.png)

### 2. Handle missing values
- **Age** → filled with the **median** (robust to the skew/outliers).
- **Embarked** → filled with the **mode** (`'S'`), the most common port.
- **Fare** → median (guards against nulls in the full Titanic set).
- **Cabin** (77 % missing) → not imputed; instead engineered into a binary
  **`HasCabin`** feature, then the raw column is dropped.

After this step **0 nulls remain**.

### 2b. Light feature engineering
- **`Title`** extracted from `Name` (Mr, Mrs, Miss, Master, Rare) — captures
  age/gender/social signal before `Name` is dropped.
- **`FamilySize`** = `SibSp + Parch + 1`, plus an **`IsAlone`** flag.
- Pure identifiers (`PassengerId`, `Name`, `Ticket`, `Cabin`) are dropped.

### 3. Convert categorical features into numerical (encoding)
Both encoding styles are demonstrated:
- **Label / binary encoding** for `Sex` (`male→0`, `female→1`) — ordinal-safe
  because it is binary.
- **One-hot encoding** for `Embarked` and `Title` (nominal, no natural order),
  using `drop_first=True` to avoid the dummy-variable trap.

### 4. Normalize / standardize the numerical features
Numerical columns (`Age`, `Fare`, `FamilySize`, `SibSp`, `Parch`) are
**standardized with `StandardScaler`** so each has **mean ≈ 0, std ≈ 1**.
A before/after histogram comparison is saved.

![Scaling before/after](outputs/04_scaling_before_after.png)

### 5. Visualize outliers with boxplots & remove them
Boxplots are drawn for the continuous features, then outliers are removed using
the **IQR rule** — keep points within `[Q1 − 1.5·IQR, Q3 + 1.5·IQR]`.
Only the truly continuous features (`Age`, `Fare`) are trimmed; discrete counts
like `FamilySize` keep their legitimate large values. **170 rows (19.1 %)** were
removed.

| Before | After |
|--------|-------|
| ![before](outputs/02_boxplots_before_outlier_removal.png) | ![after](outputs/03_boxplots_after_outlier_removal.png) |

### Final output
A **correlation heatmap** of the cleaned features is saved, and the result is
written to **`outputs/titanic_cleaned.csv`**.

![Correlation heatmap](outputs/05_correlation_heatmap.png)

---

## ✅ Result

| | Raw dataset | Cleaned dataset |
|---|---|---|
| Rows | 891 | 721 |
| Columns | 12 | 16 |
| Missing values | 879 | **0** |
| Categorical (text) columns | 5 | **0 (all numerical)** |
| Numerical features scaled | no | **yes (z-score)** |

The final `titanic_cleaned.csv` is fully numerical, has no missing values, has
outliers removed, and is scaled — ready to be fed directly into an ML model.

---

## 📝 Interview questions

Written answers to all 8 interview questions from the task brief are in
[**INTERVIEW_ANSWERS.md**](INTERVIEW_ANSWERS.md).

---

## 📌 Notes
- The dataset is included in `data/` for reproducibility. Original source:
  Data Science Dojo's public Titanic CSV.
- Every artifact in `outputs/` is regenerated from scratch on each run, so the
  pipeline is fully reproducible.
