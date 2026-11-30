import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns



import joblib

from sklearn.model_selection import (
    RandomizedSearchCV,
    cross_val_predict
)

from sklearn.metrics import (
    precision_recall_curve,
    fbeta_score,
    precision_score,
    recall_score,
    f1_score
)

from sklearn.model_selection import train_test_split

from sklearn.compose import ColumnTransformer

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)

from sklearn.impute import SimpleImputer

from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate

from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier
)
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score
)

df = pd.read_csv("ai4i2020.csv")

print("DATASET INFORMATION")

print(df.head())

df.info()

print("Dataset Shape:", df.shape)

print("Duplicate Records:", df.duplicated().sum())

print("Missing Values:")
print(df.isnull().sum())

df["Temperature Difference"] = (
    df["Process temperature [K]"]
    - df["Air temperature [K]"]
)

df["Mechanical Power [W]"] = (
    2 * np.pi *
    df["Rotational speed [rpm]"] *
    df["Torque [Nm]"] / 60
)

df["Temperature Ratio"] = (
    df["Process temperature [K]"] /
    df["Air temperature [K]"]
)

print(df.head())


print(df["Machine failure"].value_counts())

sns.countplot(
    data=df,
    x="Machine failure"
)

plt.title("Machine Failure Distribution")

plt.show()

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="Rotational speed [rpm]",
    y="Torque [Nm]",
    hue="Machine failure"
)

plt.title("Machine Failure: Torque vs RPM")

plt.show()

plt.figure(figsize=(12, 8))

sns.heatmap(
    df.select_dtypes(include=np.number).corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Machine Sensor Correlation")

plt.show()

features = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Temperature Difference",
    "Mechanical Power [W]",
    "Temperature Ratio"
]

X = df[features]

y = df["Machine failure"]

print("Features:")
print(X.head())

print("\nTarget:")
print(y.head())

categorical_features = ["Type"]

numerical_features = [
    col for col in features
    if col not in categorical_features
]

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),

    ("scaler", StandardScaler())
])


categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),

    ("encoder", OneHotEncoder(
        handle_unknown="ignore"
    ))
])


preprocessor = ColumnTransformer([
    (
        "numerical",
        numeric_transformer,
        numerical_features
    ),

    (
        "categorical",
        categorical_transformer,
        categorical_features
    )
])
X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y
)

print("Training data:", X_train.shape)

print("Testing data:", X_test.shape)
model = Pipeline([

    ("preprocessor", preprocessor),

    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))

])
model.fit(X_train, y_train)

print("MachineGuard AI training completed!")
y_pred = model.predict(X_test)

print("CLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)
y_probability = model.predict_proba(X_test)[:, 1]

pr_auc = average_precision_score(
    y_test,
    y_probability
)

print("PR-AUC:", pr_auc)
cm = confusion_matrix(y_test, y_pred)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.title("MachineGuard AI Confusion Matrix")

plt.show()

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

}
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
scoring = {
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "pr_auc": "average_precision"
}

results = []

for name, classifier in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=False
    )

    results.append({
        "Model": name,
        "Precision": scores["test_precision"].mean(),
        "Recall": scores["test_recall"].mean(),
        "F1 Score": scores["test_f1"].mean(),
        "PR-AUC": scores["test_pr_auc"].mean()
    })

results_df = pd.DataFrame(results)

print(results_df.round(4))


results_df.set_index("Model")[
    ["Precision", "Recall", "F1 Score", "PR-AUC"]
].plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("MachineGuard AI - Model Comparison")

plt.ylabel("Score")

plt.xticks(rotation=15)

plt.tight_layout()

plt.show()


# =====================================
# SELECT AND TRAIN BEST MODEL
# =====================================

best_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", models["Random Forest"])
])

# Train the model
best_model.fit(X_train, y_train)

print("Best model trained successfully!")


# =====================================
# FINAL TEST PREDICTION
# =====================================

test_predictions = best_model.predict(X_test)

test_probabilities = best_model.predict_proba(X_test)[:, 1]

print("\nFINAL CLASSIFICATION REPORT")

print(classification_report(
    y_test,
    test_predictions,
    zero_division=0
))

print(
    "Test PR-AUC:",
    average_precision_score(
        y_test,
        test_probabilities
    )
)
test_predictions = best_model.predict(X_test)

test_probabilities = best_model.predict_proba(X_test)[:, 1]

print(classification_report(
    y_test,
    test_predictions,
    zero_division=0
))

print(
    "Test PR-AUC:",
    average_precision_score(
        y_test,
        test_probabilities
    )
)



# ==========================================
# STAGE 1: HYPERPARAMETER TUNING
# ==========================================

rf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        random_state=42,
        n_jobs=-1
    ))
])

param_grid = {
    "classifier__n_estimators": [200, 300, 400],
    "classifier__max_depth": [None, 10, 20, 30],
    "classifier__min_samples_split": [2, 5, 10],
    "classifier__min_samples_leaf": [1, 2, 4],
    "classifier__max_features": ["sqrt", "log2"],
    "classifier__class_weight": [
        "balanced",
        "balanced_subsample"
    ]
}

random_search = RandomizedSearchCV(
    estimator=rf_pipeline,
    param_distributions=param_grid,
    n_iter=15,
    scoring="average_precision",
    cv=cv,
    verbose=2,
    random_state=42,
    n_jobs=-1,
    refit=True
)

print("\nStarting hyperparameter tuning...")

random_search.fit(X_train, y_train)

best_model = random_search.best_estimator_

print("\nBEST PARAMETERS:")
print(random_search.best_params_)

print("\nBEST CROSS-VALIDATION PR-AUC:")
print(random_search.best_score_)


# ==========================================
# STAGE 2: THRESHOLD OPTIMIZATION
# ==========================================

print("\nOptimizing prediction threshold...")

oof_probabilities = cross_val_predict(
    best_model,
    X_train,
    y_train,
    cv=cv,
    method="predict_proba",
    n_jobs=-1
)[:, 1]

precision, recall, thresholds = precision_recall_curve(
    y_train,
    oof_probabilities
)

# F2 gives more importance to recall
f2_scores = (
    5 * precision[:-1] * recall[:-1]
    / (4 * precision[:-1] + recall[:-1] + 1e-10)
)

best_index = np.argmax(f2_scores)

best_threshold = float(thresholds[best_index])

print("Optimized Threshold:", best_threshold)
print("OOF Precision:", precision[best_index])
print("OOF Recall:", recall[best_index])
print("OOF F2 Score:", f2_scores[best_index])


# ==========================================
# STAGE 3: FINAL TEST EVALUATION
# ==========================================

test_probabilities = best_model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

print("\nFINAL TEST CLASSIFICATION REPORT")

print(classification_report(
    y_test,
    test_predictions,
    zero_division=0
))

print("TEST PR-AUC:",
      average_precision_score(y_test, test_probabilities))

print("TEST PRECISION:",
      precision_score(y_test, test_predictions, zero_division=0))

print("TEST RECALL:",
      recall_score(y_test, test_predictions, zero_division=0))

print("TEST F1:",
      f1_score(y_test, test_predictions, zero_division=0))

print("TEST F2:",
      fbeta_score(y_test, test_predictions, beta=2, zero_division=0))

cm = confusion_matrix(y_test, test_predictions)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Failure", "Failure"],
    yticklabels=["No Failure", "Failure"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("MachineGuard AI - Final Test Results")
plt.tight_layout()
plt.show()


# ==========================================
# STAGE 4: SAVE TRAINED MODEL
# ==========================================

model_artifact = {
    "model": best_model,
    "threshold": best_threshold,
    "features": features
}

joblib.dump(
    model_artifact,
    "machineguard_model.pkl"
)

print("\nMachineGuard AI model saved successfully!")
