# data_cleaning.py
import pandas as pd
import numpy as np

INPUT_CSV = r"C:\Guvi\Swigy\Docs\swiggy.csv"   # change if different
CLEANED_CSV = "cleaned_data.csv"

def main():
    df = pd.read_csv(INPUT_CSV)

    # Add a persistent row id to preserve alignment across files
    df.insert(0, "row_id", range(0, len(df)))

    print("Original rows:", len(df))

    # 1) Drop exact duplicate rows
    df = df.drop_duplicates()
    print("After dropping exact duplicates:", len(df))

    # 2) Drop duplicate restaurant entries by (name, address) if both exist
    if "name" in df.columns and "address" in df.columns:
        before = len(df)
        df = df.drop_duplicates(subset=["name", "address"])
        print("After dropping duplicates by (name,address):", len(df), "removed:", before - len(df))

    # 3) Handle missing values
    # Drop rows missing crucial fields
    crucial = [c for c in ("id", "name", "city") if c in df.columns]
    if crucial:
        df = df.dropna(subset=crucial)
        print("After dropping rows with missing crucial fields:", len(df))

    # 4) Handle numeric columns - convert to numeric first, then fill with medians
    numeric_columns = ["rating", "rating_count", "cost"]
    
    for col in numeric_columns:
        if col in df.columns:
            print(f"Processing numeric column: {col}")
            
            # Replace common non-numeric placeholders with NaN
            df[col] = df[col].replace(['--', '-', '', 'N/A', 'NA', 'null', 'NULL'], np.nan)
            
            # Convert to numeric, coercing errors to NaN
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # Calculate median and fill NaN values
            if df[col].notna().any():  # Check if there are any non-NaN values
                median = df[col].median(skipna=True)
                df[col] = df[col].fillna(median)
                print(f"  Filled {col} NaN values with median: {median}")
            else:
                # If all values are NaN, fill with 0 or appropriate default
                default_value = 0 if col in ['rating_count', 'cost'] else 3.0  # 3.0 for rating
                df[col] = df[col].fillna(default_value)
                print(f"  All {col} values were NaN, filled with default: {default_value}")

    # 5) Fill textual columns with "Unknown"
    text_columns = ["cuisine", "lic_no", "link", "address", "menu"]
    for col in text_columns:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")

    # 6) Data validation - ensure reasonable ranges
    if 'rating' in df.columns:
        # Clip rating to valid range (0-5)
        df['rating'] = df['rating'].clip(0, 5)
        
    if 'rating_count' in df.columns:
        # Ensure rating_count is non-negative
        df['rating_count'] = df['rating_count'].clip(lower=0)
        
    if 'cost' in df.columns:
        # Ensure cost is non-negative
        df['cost'] = df['cost'].clip(lower=0)

    # 7) Final save
    df.to_csv(CLEANED_CSV, index=False)
    print(f"Cleaned data saved to {CLEANED_CSV} ({len(df)} rows)")
    
    # 8) Display final data info
    print("\n=== Final Cleaned Data Info ===")
    print(df.info())
    
    # Show summary statistics for numeric columns
    print("\n=== Numeric Columns Summary ===")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        print(df[numeric_cols].describe())
    
    # Show unique counts for categorical columns
    print("\n=== Categorical Columns Summary ===")
    categorical_cols = ['name', 'city', 'cuisine']
    for col in categorical_cols:
        if col in df.columns:
            unique_count = df[col].nunique()
            print(f"{col}: {unique_count} unique values")

if __name__ == "__main__":
    main()
