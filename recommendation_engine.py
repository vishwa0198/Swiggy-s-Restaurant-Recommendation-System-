import pandas as pd
import numpy as np
import joblib
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# === CONFIG ===
CLEANED_FILE = "cleaned_data.csv"
ENCODED_FILE = "encoded_data.csv"
ENCODER_FILE = "encoder.pkl"
SCALER_FILE = "scaler.pkl"
KMEANS_FILE = "kmeans_model.pkl"

# === LOAD DATA ===
cleaned_df = pd.read_csv(CLEANED_FILE)
# Load with lower precision to save memory
encoded_df = pd.read_csv(ENCODED_FILE, dtype=np.float32)

# Drop row_id if exists (it's not a feature)
if "row_id" in encoded_df.columns:
    encoded_df.drop(columns=["row_id"], inplace=True)

# === STEP 0: IDENTIFY AND HANDLE NON-NUMERIC COLUMNS ===
print("🔹 Checking data types...")
print(encoded_df.dtypes)
print(f"Shape: {encoded_df.shape}")

# Identify non-numeric columns
non_numeric_cols = encoded_df.select_dtypes(include=['object', 'string']).columns.tolist()
if non_numeric_cols:
    print(f"⚠️ Found non-numeric columns: {non_numeric_cols}")
    print("Sample values:")
    for col in non_numeric_cols:
        print(f"  {col}: {encoded_df[col].unique()[:5]}")
    
    # Option 1: Drop non-numeric columns if they shouldn't be there
    print(f"🔹 Dropping non-numeric columns: {non_numeric_cols}")
    encoded_df = encoded_df.drop(columns=non_numeric_cols)
    
# Ensure all remaining columns are numeric
encoded_df = encoded_df.select_dtypes(include=[np.number])
print(f"✅ Final shape after cleaning: {encoded_df.shape}")

# Check for any remaining issues
if encoded_df.empty:
    raise ValueError("No numeric columns remaining after preprocessing!")

# === STEP 1: SCALE NUMERIC FEATURES ===
numeric_cols = [col for col in ["rating", "rating_count", "cost"] if col in encoded_df.columns]
scaler = StandardScaler()

if numeric_cols:
    print(f"🔹 Scaling numeric columns: {numeric_cols}")
    encoded_df[numeric_cols] = scaler.fit_transform(encoded_df[numeric_cols])
    joblib.dump(scaler, SCALER_FILE)
    print(f"✅ Scaler saved as {SCALER_FILE}")
else:
    print("⚠️ No specific numeric columns found to scale, scaling all columns")
    encoded_df = pd.DataFrame(scaler.fit_transform(encoded_df), 
                             columns=encoded_df.columns, 
                             index=encoded_df.index)
    joblib.dump(scaler, SCALER_FILE)

# === STEP 2: K-MEANS CLUSTERING MODEL ===
print("🔹 Building K-Means clustering model...")
print(f"Data shape for clustering: {encoded_df.shape}")

# Check for NaN values
if encoded_df.isnull().any().any():
    print("⚠️ Found NaN values, filling with 0")
    encoded_df = encoded_df.fillna(0)

try:
    kmeans = KMeans(n_clusters=8, random_state=42, n_init=10)
    kmeans.fit(encoded_df)
    
    joblib.dump((kmeans, scaler), KMEANS_FILE)
    print(f"✅ KMeans model saved as {KMEANS_FILE}")
    
    # === Optional: Save clustered data ===
    encoded_df["cluster"] = kmeans.labels_
    encoded_df.to_csv("clustered_data.csv", index=False)
    print("✅ Clustered data saved as clustered_data.csv")
    
except Exception as e:
    print(f"❌ Error during clustering: {str(e)}")
    print("Data info:")
    print(encoded_df.info())
    print("\nFirst few rows:")
    print(encoded_df.head())
