import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV

from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

# Load Dataset
df = pd.read_csv("data/loan_data.csv")

X = df[
    [
        "age",
        "income",
        "credit_score",
        "existing_loans",
        "loan_amount",
        "employment_years"
    ]
]

y = df["risk_score"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Ridge Model
ridge = Ridge()

# Lambda Search
params = {
    "alpha": [0.001, 0.01, 0.1, 1, 10, 100]
}

grid = GridSearchCV(
    ridge,
    params,
    cv=5,
    scoring="r2"
)

grid.fit(X_train, y_train)

print("Best Lambda:", grid.best_params_)

best_model = grid.best_estimator_

predictions = best_model.predict(X_test)

print(
    "R2 Score:",
    r2_score(y_test, predictions)
)