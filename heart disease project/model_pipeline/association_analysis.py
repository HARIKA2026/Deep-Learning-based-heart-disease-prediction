# ==========================================================
# Fully Robust Automated Association Analysis
# Heart_Disease_Prediction.csv
# ==========================================================

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import pandas as pd
import numpy as np
import os
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# ----------------------------------------------------------
# Step 0: Check if file exists
# ----------------------------------------------------------
file_path = "Heart_Disease_Prediction.csv"
if not os.path.exists(file_path):
    raise FileNotFoundError(f"'{file_path}' not found. Please upload the dataset to the Colab file explorer (left sidebar) before running this cell.")

# ----------------------------------------------------------
# Step 1: Load Dataset
# ----------------------------------------------------------
df = pd.read_csv(file_path)
df.columns = df.columns.str.strip().str.replace(" ", "_")

# ----------------------------------------------------------
# Step 2: Detect Target Column Automatically
# ----------------------------------------------------------
possible_targets = ["Heart_Disease", "HeartDisease", "Outcome", "target","Heart Disease"]
target_column = next(col for col in possible_targets if col in df.columns)

# ----------------------------------------------------------
# Step 3: Identify Column Types
# ----------------------------------------------------------
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

if target_column in numeric_cols:
    numeric_cols.remove(target_column)
if target_column in categorical_cols:
    categorical_cols.remove(target_column)

# ----------------------------------------------------------
# Step 4: SAFE Automatic Binning of Numeric Columns
# ----------------------------------------------------------
df_binned = df.copy()

for col in numeric_cols:
    unique_vals = df[col].nunique()
    if unique_vals >= 3:
        try:
            bins = min(3, unique_vals)
            labels = [f"{col}_Low", f"{col}_Medium", f"{col}_High"][:bins]
            df_binned[col] = pd.qcut(df[col], q=bins, labels=labels, duplicates="drop")
        except Exception:
            df_binned[col] = df[col].astype(str)
    else:
        df_binned[col] = df[col].astype(str)

# ----------------------------------------------------------
# Step 5: Convert Records to Transactions
# ----------------------------------------------------------
transactions = []
for _, row in df_binned.iterrows():
    transaction = []
    for col in numeric_cols:
        transaction.append(f"{col}_{row[col]}")
    for col in categorical_cols:
        transaction.append(f"{col}_{row[col]}")
    transaction.append(f"HeartDisease_{row[target_column]}")
    transactions.append(transaction)

# ----------------------------------------------------------
# Step 6: One-Hot Encoding
# ----------------------------------------------------------
te = TransactionEncoder()
encoded = te.fit(transactions).transform(transactions)
encoded_df = pd.DataFrame(encoded, columns=te.columns_)

# ----------------------------------------------------------
# Step 7: Apriori Algorithm
# ----------------------------------------------------------
frequent_itemsets = apriori(encoded_df, min_support=0.15, use_colnames=True)

# ----------------------------------------------------------
# Step 8: Association Rules
# ----------------------------------------------------------
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.6)

# ----------------------------------------------------------
# Step 9: Rules Predicting Heart Disease
# ----------------------------------------------------------
heart_rules = rules[rules['consequents'].apply(lambda x: any("HeartDisease" in i for i in x))]

# ----------------------------------------------------------
# Step 10: Save Association Rules
# ----------------------------------------------------------

heart_rules_output = heart_rules.copy()

heart_rules_output["antecedents"] = heart_rules_output["antecedents"].apply(
    lambda x: ", ".join(sorted(list(x)))
)

heart_rules_output["consequents"] = heart_rules_output["consequents"].apply(
    lambda x: ", ".join(sorted(list(x)))
)

heart_rules_output[[
    "antecedents",
    "consequents",
    "support",
    "confidence",
    "lift"
]].to_csv("association_rules.csv", index=False)

print("Association rules saved to association_rules.csv")