import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv("dataset1.csv")

# Features (X)
X = df.drop("Output", axis=1)

# Target (y)
y = df["Output"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = RandomForestClassifier()

# Train model
model.fit(X_train, y_train)

# Evaluate model
accuracy = model.score(X_test, y_test)

print("Model Accuracy:", accuracy)

import matplotlib.pyplot as plt

feature_importance = model.feature_importances_

features = X.columns

plt.barh(features, feature_importance)
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Feature Importance")
plt.show()

def fertility_label(pred):
    if pred == 0:
        return "Low Fertility"
    else:
        return "High Fertility"

# Manual soil input (simulating farmer input)
sample = [[200, 10, 400, 7.2, 0.5, 1.0, 12, 0.3, 0.8, 1.5, 2.5, 1.5]]

# Convert to DataFrame using same column order
sample_df = pd.DataFrame(sample, columns=X.columns)

# Predict
prediction = model.predict(sample_df)
probability = model.predict_proba(sample_df)

print("Predicted Class:", fertility_label(prediction[0]))

confidence = max(probability[0]) * 100

probability = model.predict_proba(sample)
confidence = max(probability[0]) * 100

# Corrected scoring logic
if prediction[0] == 1:  # High Fertility
    soil_health_score = round(confidence, 2)
else:  # Low Fertility
    soil_health_score = round(100 - confidence, 2)

print("Soil Health Score:", soil_health_score)

if soil_health_score >= 80:
    category = "Healthy"
elif soil_health_score >= 50:
    category = "Moderate"
else:
    category = "Poor"

print("Soil Category:", category)
