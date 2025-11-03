import pandas as pd, numpy as np, joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix

df = pd.read_csv("data/creditcard.csv/creditcard.csv")
X = df.drop('Class', axis=1)
y = df['Class']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model = IsolationForest(n_estimators=200, contamination=0.005, random_state=42)
model.fit(X_train)

joblib.dump(model, "model/fraud_model.pkl")
print("✅ Model saved to model/fraud_model.pkl")

preds = model.predict(X_test)
preds = np.array([1 if p == -1 else 0 for p in preds])
print("Confusion matrix:\n", confusion_matrix(y_test, preds))
print("Classification report:\n", classification_report(y_test, preds, digits=3))
