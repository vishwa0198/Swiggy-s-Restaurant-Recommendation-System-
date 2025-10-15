## Swiggy’s Restaurant Recommendation System (Streamlit)

An end-to-end recommendation system that cleans raw restaurant data, encodes features, builds a clustering/similarity-based recommender, and serves results via a Streamlit app.

### Key Skills
- Data Preprocessing
- One-Hot Encoding
- Clustering (K-Means) and Cosine Similarity
- Streamlit Application Development
- Python (pandas, scikit-learn)

### Repository Layout
```
C:\Guvi\Swigy\
  app.py                      # Streamlit UI
  data_cleaning.py            # Cleans Docs/swiggy.csv -> cleaned_data.csv
  data_preprocessing.py       # Encodes features -> encoded_data.csv, encoder.pkl
  create_encoder_simple.py    # Alternative simple encoder (city+cuisine only)
  recommendation_engine.py    # Builds KMeans model -> kmeans_model.pkl
  cleaned_data.csv            # Output of cleaning step
  encoded_data.csv            # Output of preprocessing step (can be large)
  clustered_data.csv          # Optional: encoded data with cluster labels
  encoder.pkl                 # OneHotEncoder for app inputs
  label_encoders.pkl          # LabelEncoders for high-cardinality cols (if used)
  scaler.pkl                  # StandardScaler used with KMeans
  kmeans_model.pkl            # Persisted (KMeans, scaler)
  Docs/swiggy.csv             # Raw dataset (input)
```

---

## 1) Setup

### Prerequisites
- Python 3.10+ (recommended)
- Windows PowerShell or a terminal

### Create and activate a virtual environment
```powershell
cd C:\Guvi\Swigy
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install dependencies
```powershell
pip install -r requirements.txt
```

---

## 2) Data Pipeline

### Step A: Cleaning
Reads `Docs/swiggy.csv`, removes duplicates, fixes missing values, validates ranges, and writes `cleaned_data.csv` with a stable `row_id` for alignment.
```powershell
python data_cleaning.py
```
Output: `cleaned_data.csv`

### Step B: Preprocessing & Encoding
Encodes categorical and numeric features, ensuring everything is numeric. Saves `encoded_data.csv` and an `encoder.pkl` used by the app.
```powershell
python data_preprocessing.py
```
Outputs: `encoded_data.csv`, `encoder.pkl`, optionally `label_encoders.pkl`

Notes:
- If you prefer a minimal feature space (city + cuisine only), you can alternatively run:
```powershell
python create_encoder_simple.py
```
This also creates `encoder.pkl` and a matching `encoded_data.csv` including numeric columns when present.

### Step C: Build Recommendation Model (K-Means)
Trains K-Means over the encoded dataset, persists the scaler and model, and optionally saves cluster assignments.
```powershell
python recommendation_engine.py
```
Outputs: `kmeans_model.pkl`, `scaler.pkl`, `clustered_data.csv`

---

## 3) Run the Streamlit App

```powershell
streamlit run app.py
```

In the UI you can:
- Select City and Cuisine (or keep as Any)
- Choose a method: Cosine Similarity or K-Means Clustering
- View top recommendations and quick data insights

Requirements for the app to run:
- `cleaned_data.csv` must exist
- `encoder.pkl` must exist (from Step B)
- `encoded_data.csv` should exist for similarity and clustering
- `kmeans_model.pkl` and `scaler.pkl` are needed for the K-Means option

---

## 4) Methodology

- Data Cleaning (`data_cleaning.py`):
  - Drops exact duplicates and duplicates by `(name, address)` where available
  - Ensures crucial fields (`id`, `name`, `city`) are present; drops rows missing them
  - Converts `rating`, `rating_count`, `cost` to numeric and imputes sensible values
  - Clips to valid ranges and fills missing text columns with "Unknown"
  - Adds `row_id` to guarantee alignment across artifacts

- Preprocessing (`data_preprocessing.py`):
  - One-hot encodes low-cardinality categoricals; label-encodes high-cardinality ones
  - Preserves and aligns indices using `row_id`
  - Saves `encoder.pkl` (simple OneHotEncoder for app input compatibility)

- Recommendation (`recommendation_engine.py` and `app.py`):
  - Cosine Similarity compares the encoded user vector to rows in `encoded_data.csv`
  - K-Means assigns the user to a cluster using the saved scaler and model
  - Results are mapped back to `cleaned_data.csv` via index/row order alignment

---

## 5) Verifications & Tips

- Index Alignment: `data_cleaning.py` inserts a `row_id`. `data_preprocessing.py` preserves it and re-inserts it as the first column in `encoded_data.csv`. Ensure the lengths of `cleaned_data.csv` and `encoded_data.csv` match.
- Large Files: `encoded_data.csv` can get large. If needed, consider using Parquet for faster I/O (optional; app currently expects CSV).
- Optional Files: `category_mappings.pkl` is not required; the app handles its absence.

---

## 6) Evaluation (How to check results)

- Recommendation Quality: sanity-check results for varied cuisines and cities; verify top items have higher ratings and/or relevance.
- App Usability: ensure city/cuisine filters and method switch work; verify recommendations render quickly.
- Data Alignment: confirm counts match and that selecting recommendations surfaces valid rows from `cleaned_data.csv`.

---

## 7) Troubleshooting

- Missing encoder error in app: run `python data_preprocessing.py` or `python create_encoder_simple.py`.
- K-Means option disabled: run `python recommendation_engine.py` to create `kmeans_model.pkl` and `scaler.pkl`.
- Path issues: on Windows, ensure the project is under `C:\Guvi\Swigy` and that `Docs/swiggy.csv` exists.

---

## 8) License
Internal/educational project. Add your preferred license if open-sourcing.


