import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("Heart_Disease_Prediction.csv")

# Remove target column
X = df.drop(columns=["Heart Disease"])

# Create scaler
scaler = StandardScaler()
scaler.fit(X)

# Save scaler
with open("heart_scaler.pkl", "wb") as f:
    pickle.dump({"scaler": scaler}, f)

print("Scaler saved successfully!")