# STEP 1: Import Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# STEP 2: Load Dataset
df = pd.read_csv("eduaccess_dataset_500.csv")

# STEP 3: Split Features and Target
X = df.drop("learning_gap", axis=1)
y = df["learning_gap"]

# STEP 4: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ================================
# 🔹 MODEL 1: Decision Tree
# ================================
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)

y_pred_dt = dt_model.predict(X_test)

print("Decision Tree Accuracy:", accuracy_score(y_test, y_pred_dt))
print(classification_report(y_test, y_pred_dt))


# ================================
# 🔥 MODEL 2: Random Forest (BEST)
# ================================
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)

print("Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))


# ================================
# 💾 SAVE BEST MODEL
# ================================
joblib.dump(rf_model, "eduaccess_model.pkl")

print("Model saved as eduaccess_model.pkl")