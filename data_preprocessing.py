# data_preprocessing.py
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import numpy as np

CLEANED_CSV = "cleaned_data.csv"
ENCODED_CSV = "encoded_data.csv"
ENCODER_FILE = "encoder.pkl"

def main():
    df = pd.read_csv(CLEANED_CSV)
    if "row_id" not in df.columns:
        raise RuntimeError("cleaned_data.csv must include 'row_id' column. Run data_cleaning.py first.")

    print(f"Loaded data: {df.shape}")
    
    # Keep row_id aside
    row_ids = df["row_id"].astype(int)

    # Analyze categorical columns first
    categorical_cols = ["name", "city", "cuisine"]
    
    print("\n=== Categorical Column Analysis ===")
    for col in categorical_cols:
        if col in df.columns:
            unique_count = df[col].nunique()
            print(f"{col}: {unique_count} unique values")
        else:
            print(f"Warning: Column '{col}' not found")
            df[col] = "Unknown"

    # Strategy: Only one-hot encode low cardinality columns
    # Use label encoding or other methods for high cardinality columns
    
    low_cardinality_cols = []
    high_cardinality_cols = []
    
    for col in categorical_cols:
        if col in df.columns:
            unique_count = df[col].nunique()
            if unique_count <= 50:  # Threshold for one-hot encoding
                low_cardinality_cols.append(col)
            else:
                high_cardinality_cols.append(col)
    
    print(f"\nLow cardinality (One-Hot): {low_cardinality_cols}")
    print(f"High cardinality (Alternative encoding): {high_cardinality_cols}")
    
    # Start with numeric columns
    numeric_cols = [c for c in df.columns if c not in categorical_cols and c != "row_id"]
    final_df = df[numeric_cols].copy()
    final_df.index = row_ids
    
    # One-hot encode low cardinality columns
    if low_cardinality_cols:
        print(f"\nOne-hot encoding: {low_cardinality_cols}")
        onehot_encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        onehot_encoded = onehot_encoder.fit_transform(df[low_cardinality_cols])
        
        onehot_cols = onehot_encoder.get_feature_names_out(low_cardinality_cols)
        onehot_df = pd.DataFrame(onehot_encoded, columns=onehot_cols, index=row_ids)
        
        final_df = pd.concat([final_df, onehot_df], axis=1)
        
        # Save one-hot encoder
        joblib.dump(onehot_encoder, "onehot_encoder.pkl")
        print(f"One-hot encoded shape: {onehot_df.shape}")
    
    # Handle high cardinality columns with label encoding
    label_encoders = {}
    for col in high_cardinality_cols:
        if col in df.columns:
            print(f"Label encoding: {col}")
            label_encoder = LabelEncoder()
            encoded_values = label_encoder.fit_transform(df[col].astype(str))
            final_df[f"{col}_label"] = encoded_values
            label_encoders[col] = label_encoder
    
    # Special handling for restaurant names using frequency encoding
    if 'name' in high_cardinality_cols:
        print("Adding frequency encoding for restaurant names...")
        name_counts = df['name'].value_counts()
        final_df['name_frequency'] = df['name'].map(name_counts).values
        
        # Also add name length as a feature
        final_df['name_length'] = df['name'].str.len()
    
    # Save label encoders
    if label_encoders:
        joblib.dump(label_encoders, "label_encoders.pkl")
    
    # Sort by row_id and save
    final_df = final_df.sort_index()
    
    # Add row_id back as a column
    final_df.insert(0, "row_id", final_df.index)
    
    # Save final dataset
    final_df.to_csv(ENCODED_CSV, index=False)
    
    print(f"\n=== Preprocessing Completed ===")
    print(f"Final shape: {final_df.shape}")
    print(f"Saved to: {ENCODED_CSV}")
    print(f"Memory usage: {final_df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    # Show column summary
    print(f"\nFinal columns ({len(final_df.columns)}):")
    for i, col in enumerate(final_df.columns):
        print(f"  {i+1:2d}. {col}")
    
    # Save a simple encoder for the main categorical columns (for compatibility)
    simple_encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    if low_cardinality_cols:
        simple_encoder.fit(df[low_cardinality_cols])
    joblib.dump(simple_encoder, ENCODER_FILE)
    
    print(f"\nSaved encoders:")
    if low_cardinality_cols:
        print(f"- onehot_encoder.pkl (for {low_cardinality_cols})")
    if label_encoders:
        print(f"- label_encoders.pkl (for {list(label_encoders.keys())})")
    print(f"- {ENCODER_FILE} (main encoder)")

if __name__ == "__main__":
    main()
