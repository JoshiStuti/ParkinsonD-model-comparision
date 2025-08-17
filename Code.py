import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn import svm
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

# Load dataset
data = pd.read_csv("C:\\Users\\joshi\\OneDrive\\Desktop\\Projects\\Parkinson\\parkinsons.csv")

# Preprocessing
X = data.drop(columns=['name','status'], axis=1)
y = data['status']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Models to compare
models = {
    "SVM": svm.SVC(kernel='linear', probability=True),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42)
}

results = []

# Train & evaluate each model
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:,1])
    results.append([name, acc, auc])
    print(f"\n{name} Results:")
    print(classification_report(y_test, y_pred))

# Comparison Table
results_df = pd.DataFrame(results, columns=["Model", "Accuracy", "ROC-AUC"])
print("\nComparison Table:\n", results_df)
