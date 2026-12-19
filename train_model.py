import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "crop_recommendation_demo.csv"
df = pd.read_csv(DATA)

features = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
X, y = df[features], df["label"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
model.fit(X_train, y_train)
pred = model.predict(X_test)

print(f"Test accuracy: {accuracy_score(y_test, pred):.3f}")
print(classification_report(y_test, pred))
joblib.dump(model, ROOT / "crop_model.pkl")
print("Saved model to crop_model.pkl")
