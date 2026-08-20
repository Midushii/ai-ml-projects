
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

df = pd.read_csv("placement.csv")

df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

X = df.iloc[:, :-1]   # cgpa, iq
y = df.iloc[:, -1]    # placement

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

clf = LogisticRegression()
clf.fit(X_train_scaled, y_train)

y_pred = clf.predict(X_test_scaled)
print(f"Test accuracy: {accuracy_score(y_test, y_pred):.2f}")

joblib.dump(clf, "model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("Saved model.pkl and scaler.pkl")
