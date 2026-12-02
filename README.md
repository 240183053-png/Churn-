# Customer Churn Prediction using Logistic Regression

## Project Overview

This project predicts whether a telecom customer will leave the company or stay.

This is a **binary classification** problem:

- `0` = customer did not churn
- `1` = customer churned

The model is built using **Logistic Regression**.

The main goal of this project is to understand how Logistic Regression works in a real business problem and how customer information can be used to predict churn.

---

## Dataset

Dataset: **Telco Customer Churn Dataset** from Kaggle.

The dataset contains information about telecom customers, including their contract type, monthly charges, total charges, internet service, payment method, and churn status.

In this project, I used only the most important columns to keep the model simple and understandable.

### Selected Features

| Column | Description |
|---|---|
| `tenure` | Number of months the customer has stayed with the company |
| `Contract` | Type of customer contract |
| `MonthlyCharges` | Amount the customer pays every month |
| `TotalCharges` | Total amount paid by the customer |
| `InternetService` | Type of internet service used by the customer |
| `PaymentMethod` | Customer payment method |

### Target Variable

| Column | Description |
|---|---|
| `Churn` | Whether the customer left the company or not |

The target variable was converted into binary values:

- `No` → `0`
- `Yes` → `1`

---

## Business Problem

Customer churn is an important problem for telecom companies.

If a company can predict which customers are likely to leave, it can take action earlier.

For example, the company can:

- offer discounts
- improve customer service
- give special offers
- create customer retention strategies

This can help the company reduce customer loss and improve revenue.

---

## Project Goal

The goal of this project is to build a Logistic Regression model that can predict customer churn.

The model answers this question:

> Is this customer likely to leave the company?

The model predicts:

```text
0 = customer will stay
1 = customer will churn
```

---

## Why Logistic Regression?

Logistic Regression is used because the target variable has only two classes:

```text
Churn = Yes or No
```

Logistic Regression predicts the probability of class `1`.

In this project:

```text
Class 1 = customer churned
```

So the model predicts the probability that a customer will leave the company.

---

## Project Workflow

The project follows these steps:

```text
1. Import libraries
2. Load dataset
3. Select important columns
4. Clean the data
5. Encode the target variable
6. Encode categorical features
7. Split data into training and testing sets
8. Scale the features
9. Train Logistic Regression model
10. Make predictions
11. Evaluate the model
12. Interpret model coefficients
13. Write business conclusion
```

---

## Libraries Used

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
```

---

## Data Loading

```python
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

df.head()
```

---

## Feature Selection

Only selected columns were used in this project:

```python
df = df[
    [
        "tenure",
        "Contract",
        "MonthlyCharges",
        "TotalCharges",
        "InternetService",
        "PaymentMethod",
        "Churn"
    ]
]

df.head()
```

These columns were selected because they are easy to understand and useful for predicting churn.

---

## Data Cleaning

The `TotalCharges` column was converted to numeric format.

```python
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
```

Missing values were checked:

```python
df.isnull().sum()
```

Rows with missing values were removed:

```python
df = df.dropna()
```

---

## Target Encoding

The target column `Churn` was converted into binary values:

```python
df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})
```

After encoding:

```text
0 = customer did not churn
1 = customer churned
```

---

## Exploratory Data Analysis

Class distribution was checked:

```python
df["Churn"].value_counts()
```

Class distribution in percentage:

```python
df["Churn"].value_counts(normalize=True) * 100
```

Average values by churn status:

```python
df.groupby("Churn")[["tenure", "MonthlyCharges", "TotalCharges"]].mean()
```

This helps understand how churned and non-churned customers are different.

---

## Encoding Categorical Features

Categorical columns were converted into numerical columns using one-hot encoding.

Categorical columns:

```text
Contract
InternetService
PaymentMethod
```

Code:

```python
df_encoded = pd.get_dummies(
    df,
    columns=["Contract", "InternetService", "PaymentMethod"],
    drop_first=True
)

df_encoded.head()
```

One-hot encoding is needed because Logistic Regression works with numbers, not text.

---

## Train-Test Split

The data was divided into features `X` and target `y`.

```python
X = df_encoded.drop("Churn", axis=1)
y = df_encoded["Churn"]
```

Then the dataset was split into training and testing sets.

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

`stratify=y` was used to keep the same class distribution in both train and test sets.

---

## Feature Scaling

Features were scaled using `StandardScaler`.

```python
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

Scaling is important because Logistic Regression can work better when features have a similar scale.

---

## Model Training

The Logistic Regression model was trained using the training data.

```python
model = LogisticRegression(max_iter=1000)

model.fit(X_train_scaled, y_train)
```

---

## Predictions

Class predictions:

```python
y_pred = model.predict(X_test_scaled)
```

Probability predictions:

```python
y_proba = model.predict_proba(X_test_scaled)[:, 1]
```

`predict()` gives the final class:

```text
0 or 1
```

`predict_proba()` gives the probability of churn.

---

## Model Evaluation

The model was evaluated using common classification metrics.

```python
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
```

Confusion matrix:

```python
cm = confusion_matrix(y_test, y_pred)
print(cm)
```

Classification report:

```python
print(classification_report(y_test, y_pred))
```

---

## Evaluation Metrics Explanation

| Metric | Meaning |
|---|---|
| Accuracy | How many total predictions were correct |
| Precision | How many predicted churn customers actually churned |
| Recall | How many real churn customers the model found |
| F1 Score | Balance between precision and recall |
| Confusion Matrix | Shows correct and incorrect predictions |

---

## Why Recall is Important

In customer churn prediction, **recall** is very important.

A false negative means:

```text
The customer actually churned, but the model predicted that the customer would stay.
```

This is bad for business because the company loses the chance to keep that customer.

So, in churn prediction, finding as many real churn customers as possible is very important.

---

## Results

Model results:

```text
Accuracy: ...
Precision: ...
Recall: ...
F1 Score: ...
```

Confusion Matrix:

```text
[[TN FP]
 [FN TP]]
```

After running the notebook, replace the dots with the real results.

---

## Coefficient Interpretation

Logistic Regression coefficients show how each feature affects the probability of churn.

```python
coefficients = pd.DataFrame({
    "feature": X.columns,
    "coefficient": model.coef_[0]
})

coefficients.sort_values(by="coefficient", ascending=False)
```

### How to interpret coefficients

Positive coefficient:

```text
Increases churn probability
```

Negative coefficient:

```text
Decreases churn probability
```

Example interpretation:

- Customers with month-to-month contracts may have higher churn probability.
- Customers with long-term contracts may have lower churn probability.
- Higher monthly charges may increase churn probability.
- Higher tenure may decrease churn probability.

---

## Key Insights

Main insights from this project:

- Customers with short tenure are more likely to churn.
- Customers with month-to-month contracts are more likely to churn.
- Customers with long-term contracts are less likely to churn.
- Monthly charges can influence churn probability.
- Logistic Regression is a good baseline model for customer churn prediction.

---

## Full Code

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Load dataset
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

# Select important columns
df = df[
    [
        "tenure",
        "Contract",
        "MonthlyCharges",
        "TotalCharges",
        "InternetService",
        "PaymentMethod",
        "Churn"
    ]
]

# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Remove missing values
df = df.dropna()

# Encode target variable
df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

# Encode categorical features
df_encoded = pd.get_dummies(
    df,
    columns=["Contract", "InternetService", "PaymentMethod"],
    drop_first=True
)

# Split features and target
X = df_encoded.drop("Churn", axis=1)
y = df_encoded["Churn"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scale features
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Logistic Regression model
model = LogisticRegression(max_iter=1000)

model.fit(X_train_scaled, y_train)

# Predictions
y_pred = model.predict(X_test_scaled)
y_proba = model.predict_proba(X_test_scaled)[:, 1]

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Classification Report:")
print(classification_report(y_test, y_pred))

# Coefficient interpretation
coefficients = pd.DataFrame({
    "feature": X.columns,
    "coefficient": model.coef_[0]
})

print(coefficients.sort_values(by="coefficient", ascending=False))
```

---

## Project Structure

```text
customer-churn-logistic-regression/
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── notebooks/
│   └── churn_prediction.ipynb
│
├── README.md
└── requirements.txt
```

---

## How to Run the Project

Clone the repository:

```bash
git clone https://github.com/your-username/customer-churn-logistic-regression.git
```

Go to the project folder:

```bash
cd customer-churn-logistic-regression
```

Install required libraries:

```bash
pip install pandas numpy matplotlib scikit-learn
```

Run Jupyter Notebook:

```bash
jupyter notebook
```

Or run the Python file:

```bash
python churn_prediction.py
```

---

## Requirements

```text
pandas
numpy
matplotlib
scikit-learn
```

You can create a `requirements.txt` file with:

```text
pandas
numpy
matplotlib
scikit-learn
```

Install all requirements:

```bash
pip install -r requirements.txt
```

---

## Final Conclusion

In this project, I built a Logistic Regression model to predict customer churn.

The target variable was `Churn`, where:

```text
0 = customer did not churn
1 = customer churned
```

The model used customer information such as tenure, contract type, monthly charges, total charges, internet service, and payment method.

Logistic Regression was useful because it predicted not only the final class but also the probability of churn.

This project shows how machine learning can help businesses identify customers who are likely to leave and take action before losing them.

---

## Future Improvements

Possible improvements:

- Add more features from the original dataset
- Try other models such as Random Forest or XGBoost
- Tune the classification threshold
- Use ROC-AUC score
- Handle class imbalance
- Deploy the model using Streamlit

---

Original project: [Customer Churn Prediction](https://github.com/kokenaibek06/churn)
