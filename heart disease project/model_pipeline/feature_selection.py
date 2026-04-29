import pandas as pd
import numpy as np
import json
from pathlib import Path

# ==========================================================
# Paths
# ==========================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "Heart_Disease_Prediction.csv"
OUTPUT_PATH = BASE_DIR / "selected_features.json"

# ==========================================================
# Configuration
# ==========================================================
TARGET_COLUMN = "Heart Disease"
THRESHOLD = 0.6

# ==========================================================
# Load Dataset
# ==========================================================
if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df_original = pd.read_csv(DATA_PATH)
df_binary = df_original.copy()

print(f"Dataset loaded: {DATA_PATH}")
print(f"Shape: {df_original.shape}")

# ==========================================================
# Target Encoding
# ==========================================================
if TARGET_COLUMN not in df_original.columns:
    raise ValueError(f"Target column '{TARGET_COLUMN}' not found")

y = df_original[TARGET_COLUMN].map({"Presence": 1, "Absence": 0}).values

if np.any(pd.isnull(y)):
    raise ValueError("Target column contains invalid values")

# ==========================================================
# Convert Continuous Features → Binary (Median Split)
# ==========================================================
print("\n=== Converting Continuous Features to Binary ===")

for col in df_binary.columns:
    if col == TARGET_COLUMN:
        continue

    unique_count = df_binary[col].nunique()
    print(f"{col}: {unique_count} unique values")

    if unique_count > 10:
        median = df_binary[col].median()
        df_binary[col] = (df_binary[col] >= median).astype(int)

# ==========================================================
# Feature Matrix
# ==========================================================
df_features = df_binary.drop(columns=[TARGET_COLUMN])
feature_names = df_features.columns.to_numpy()

print(f"\nFeatures shape: {df_features.shape}")

# ==========================================================
# Unique Classes Per Feature
# ==========================================================
print("\n=== Unique Classes Per Feature ===")

unique_classes = []

for col in feature_names:
    uniq = np.sort(df_features[col].unique())
    unique_classes.append(uniq)
    print(f"{col}: {uniq}")

unique_classes = np.array(unique_classes, dtype=object)

# ==========================================================
# Influence Calculation (Bayesian)
# ==========================================================
print("\n=== Calculating Influence P(HeartDisease=1 | Feature) ===")

influence_scores = []
feature_influence_map = {}

for i, col in enumerate(feature_names):
    col_influence = {}

    for c in unique_classes[i]:
        n_feature_c = (df_features[col] == c).sum()
        count_both = ((df_features[col] == c) & (y == 1)).sum()

        prob = count_both / n_feature_c if n_feature_c > 0 else 0
        col_influence[int(c)] = float(prob)

    influence_scores.append(col_influence)
    feature_influence_map[col] = col_influence

    print(f"{col}: {col_influence}")

# ==========================================================
# Ranking Features
# ==========================================================
max_influence = np.array([max(scores.values()) for scores in influence_scores])

sorted_indices = np.argsort(max_influence)[::-1]
sorted_features = feature_names[sorted_indices]
sorted_max_inf = max_influence[sorted_indices]

# ==========================================================
# Apply Threshold
# ==========================================================
qualified_mask = sorted_max_inf >= THRESHOLD
selected_features = sorted_features[qualified_mask]
qualified_probs = sorted_max_inf[qualified_mask]

selected_df = df_features[selected_features]

# ==========================================================
# Display Results
# ==========================================================
print("\n=== ALL FEATURES (Descending Influence) ===")
for feat, prob in zip(sorted_features, sorted_max_inf):
    print(f"{feat}: {prob:.3f}")

print("\n=== SELECTED FEATURES (≥ 60%) ===")
for feat, prob in zip(selected_features, qualified_probs):
    print(f"{feat}: {prob:.3f}")

print(f"\nFeatures kept: {len(selected_features)}/{len(feature_names)}")
print(f"Reduced shape: {selected_df.shape}")

# ==========================================================
# Save Results
# ==========================================================
output_data = {
    "selected_features": selected_features.tolist(),
    "qualified_probabilities": qualified_probs.tolist(),
    "all_features_sorted": sorted_features.tolist(),
    "all_probabilities": sorted_max_inf.tolist(),
    "feature_influence": feature_influence_map
}

with open(OUTPUT_PATH, "w") as f:
    json.dump(output_data, f, indent=4)

print(f"\n✅ Selected features saved to: {OUTPUT_PATH}")