import pandas as pd
import joblib
import json
from sklearn.preprocessing import OneHotEncoder
from scipy.sparse import csr_matrix, hstack, save_npz
import numpy as np

# Load your cleaned data
print("Loading cleaned data...")
cleaned_df = pd.read_csv("cleaned_data.csv")

print(f"Dataset shape: {cleaned_df.shape}")
print("Unique values per column:")
for col in ["name", "city", "cuisine"]:
    if col in cleaned_df.columns:
        unique_count = cleaned_df[col].nunique()
        print(f"  {col}: {unique_count} unique values")

# Check if required columns exist
required_cols = ["city", "cuisine"]  # Remove "name" to reduce dimensionality
missing_cols = [col for col in required_cols if col not in cleaned_df.columns]

if missing_cols:
    print(f"Missing columns: {missing_cols}")
    print(f"Available columns: {list(cleaned_df.columns)}")
    exit(1)

# Strategy 1: Only encode city and cuisine (skip restaurant names)
print("Creating encoder for city and cuisine only...")
encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')

# Fit the encoder on city and cuisine only
encoder.fit(cleaned_df[["city", "cuisine"]])

# Save the fitted encoder
joblib.dump(encoder, "encoder.pkl")
print("✅ Fitted encoder saved as encoder.pkl")

# Test the encoder
print("Testing encoder...")
test_input = pd.DataFrame([{"city": "Test City", "cuisine": "Test Cuisine"}])
encoded_test = encoder.transform(test_input)
print(f"✅ Encoder test successful. Output shape: {encoded_test.shape}")

# Create encoded data file
print("Creating encoded data...")
encoded_data = encoder.transform(cleaned_df[["city", "cuisine"]])
feature_names = encoder.get_feature_names_out(["city", "cuisine"])
encoded_df = pd.DataFrame(encoded_data, columns=feature_names)

# Add row_id if it exists in original data
if "row_id" in cleaned_df.columns:
    encoded_df["row_id"] = cleaned_df["row_id"].values
else:
    encoded_df["row_id"] = range(len(encoded_df))

# Add numeric columns if they exist
numeric_cols = ["rating", "rating_count", "cost"]
for col in numeric_cols:
    if col in cleaned_df.columns:
        encoded_df[col] = cleaned_df[col].values

encoded_df.to_csv("encoded_data.csv", index=False)
print("✅ Encoded data saved as encoded_data.csv")
print(f"Final encoded data shape: {encoded_df.shape}")

# --- Save as scipy sparse .npz for fast app loading ---
print("\nSaving sparse format for fast loading...")

ohe_col_names = list(feature_names)
numeric_col_names = ["row_id"] + [c for c in ["rating", "rating_count", "cost"] if c in encoded_df.columns]

# OHE part → sparse (mostly zeros, very compressible)
ohe_sparse = csr_matrix(encoded_df[ohe_col_names].values.astype(np.float32))

# Numeric part → sparse (small, dense enough not to matter)
numeric_sparse = csr_matrix(encoded_df[numeric_col_names].values.astype(np.float32))

# Stack horizontally and save
full_sparse = hstack([ohe_sparse, numeric_sparse], format="csr")
save_npz("encoded_data.npz", full_sparse)

# Save column order so app.py can reconstruct column names
all_col_names = ohe_col_names + numeric_col_names
with open("encoded_columns.json", "w") as f:
    json.dump(all_col_names, f)

import os
npz_size_mb = os.path.getsize("encoded_data.npz") / 1024**2
print(f"✅ Sparse data saved as encoded_data.npz ({npz_size_mb:.1f} MB vs {os.path.getsize('encoded_data.csv')/1024**2:.0f} MB CSV)")
print(f"✅ Column names saved as encoded_columns.json")