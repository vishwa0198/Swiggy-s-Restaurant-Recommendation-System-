import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import load_npz

st.set_page_config(page_title="Restaurant Recommendation System", layout="wide")

# ===============================
# LOAD DATA AND MODELS
# ===============================

@st.cache_data
def load_cleaned():
    try:
        df = pd.read_csv(r"cleaned_data.csv")
        return df
    except Exception as e:
        st.error(f"Error loading cleaned data: {str(e)}")
        return pd.DataFrame()

@st.cache_data
def load_encoded():
    """Load encoded data: prefers the fast sparse .npz, falls back to CSV."""
    try:
        if os.path.exists("encoded_data.npz") and os.path.exists("encoded_columns.json"):
            sparse = load_npz("encoded_data.npz")
            with open("encoded_columns.json") as f:
                cols = json.load(f)
            # Convert to dense numpy array then wrap in DataFrame — avoids
            # slow sparse-DataFrame operations later while keeping memory low
            arr = sparse.toarray().astype(np.float32)
            return pd.DataFrame(arr, columns=cols)
        # Fallback: plain CSV
        return pd.read_csv("encoded_data.csv", dtype=np.float32)
    except Exception as e:
        st.error(f"Error loading encoded data: {str(e)}")
        return pd.DataFrame()

@st.cache_resource
def load_encoder():
    try:
        encoder = joblib.load(r"encoder.pkl")
        return encoder
    except Exception as e:
        st.error(f"Error loading encoder: {str(e)}")
        return None

@st.cache_resource
def load_scaler():
    try:
        return joblib.load(r"scaler.pkl")
    except:
        return None

@st.cache_resource
def load_kmeans():
    try:
        return joblib.load(r"kmeans_model.pkl")
    except:
        return None

cleaned_df = load_cleaned()
# encoded_df is loaded lazily inside the button handler to avoid blocking startup
encoder = load_encoder()
scaler = load_scaler()
kmeans_model = load_kmeans()

if cleaned_df.empty or encoder is None:
    st.error("Cannot load required data. Please run the encoder creation script first.")
    st.stop()

st.title("🍽️ Swiggy-style Restaurant Recommendation System")
st.markdown("---")

# ===============================
# USER INPUT SECTION
# ===============================

col1, col2, col3, col4 = st.columns(4)
with col1:
    cities = ["Any"] + sorted(cleaned_df['city'].dropna().unique().tolist())
    city = st.selectbox("Select City", options=cities)

with col2:
    cuisines = ["Any"] + sorted(cleaned_df['cuisine'].dropna().unique().tolist())
    cuisine = st.selectbox("Select Cuisine", options=cuisines)

with col3:
    budget = st.number_input("Max Budget (₹)", min_value=0, value=500, step=50)

with col4:
    min_rating = st.slider("Min Rating", min_value=0.0, max_value=5.0, value=3.0, step=0.5)

method = st.radio("Choose Recommendation Method", ["Cosine Similarity", "K-Means Clustering", "Filtered Search"])

# ===============================
# HELPER FUNCTIONS
# ===============================

def build_user_vector(enc_df, city, cuisine, min_rating, budget):
    """Build a feature vector whose columns match enc_df (excluding row_id)."""
    try:
        feature_cols = [c for c in enc_df.columns if c != "row_id"]
        # Use an empty string when "Any" is selected so handle_unknown='ignore'
        # sets all OHE columns for that feature to 0 (neutral — no city/cuisine bias)
        city_val = city if city != "Any" else ""
        cuisine_val = cuisine if cuisine != "Any" else ""
        input_df = pd.DataFrame([{"city": city_val, "cuisine": cuisine_val}])
        ohe_vector = encoder.transform(input_df)[0]
        ohe_names = list(encoder.get_feature_names_out(["city", "cuisine"]))

        user_row = {}
        for col in feature_cols:
            if col in ohe_names:
                user_row[col] = float(ohe_vector[ohe_names.index(col)])
            elif col == "rating":
                user_row[col] = float(min_rating)
            elif col == "cost":
                user_row[col] = float(budget)
            else:
                user_row[col] = 0.0
        return pd.DataFrame([user_row], columns=feature_cols)
    except Exception as e:
        st.error(f"Error building user vector: {str(e)}")
        return None

def recommend_by_cosine(city, cuisine, min_rating, budget, top_n=10):
    """Recommends restaurants using cosine similarity against the full encoded feature space."""
    enc_df = load_encoded()
    if enc_df.empty:
        st.warning("Encoded data not found. Run create_encoder_simple.py first.")
        return pd.DataFrame()

    feature_cols = [c for c in enc_df.columns if c != "row_id"]
    # to_numpy() handles both sparse and dense DataFrames
    enc_matrix = enc_df[feature_cols].to_numpy(dtype=np.float32, na_value=0.0)

    user_vec = build_user_vector(enc_df, city, cuisine, min_rating, budget)
    if user_vec is None:
        return pd.DataFrame()

    sim_scores = cosine_similarity(user_vec.values, enc_matrix)[0]
    top_indices = np.argsort(sim_scores)[::-1]

    results = cleaned_df.iloc[top_indices].copy()
    if budget > 0 and "cost" in results.columns:
        results = results[results["cost"] <= budget]
    if "rating" in results.columns:
        results = results[results["rating"] >= min_rating]
    return results.head(top_n)

def recommend_by_kmeans(city, cuisine, min_rating, budget, top_n=10):
    """Recommends restaurants using K-Means cluster assignment."""
    if kmeans_model is None:
        st.warning("K-Means model not found. Run recommendation_engine.py first.")
        return pd.DataFrame()

    enc_df = load_encoded()
    if enc_df.empty:
        st.warning("Encoded data not found. Run create_encoder_simple.py first.")
        return pd.DataFrame()

    kmeans, scaler_model = kmeans_model
    feature_cols = [c for c in enc_df.columns if c != "row_id"]
    enc_matrix = scaler_model.transform(enc_df[feature_cols].to_numpy(dtype=np.float32, na_value=0.0))

    user_vec = build_user_vector(enc_df, city, cuisine, min_rating, budget)
    if user_vec is None:
        return pd.DataFrame()

    user_scaled = scaler_model.transform(user_vec.values)
    user_cluster = kmeans.predict(user_scaled)[0]
    cluster_indices = np.where(kmeans.labels_ == user_cluster)[0]

    results = cleaned_df.iloc[cluster_indices].copy()
    if budget > 0 and "cost" in results.columns:
        results = results[results["cost"] <= budget]
    if "rating" in results.columns:
        results = results[results["rating"] >= min_rating]
    return results.sort_values("rating", ascending=False).head(top_n)

def recommend_filtered(city, cuisine, min_rating, budget, top_n=10):
    """Get recommendations using direct column filtering."""
    try:
        filtered_df = cleaned_df.copy()
        if city != "Any":
            filtered_df = filtered_df[filtered_df['city'].str.contains(city, case=False, na=False)]
        if cuisine != "Any":
            filtered_df = filtered_df[filtered_df['cuisine'].str.contains(cuisine, case=False, na=False)]
        if budget > 0 and "cost" in filtered_df.columns:
            filtered_df = filtered_df[filtered_df["cost"] <= budget]
        if "rating" in filtered_df.columns:
            filtered_df = filtered_df[filtered_df["rating"] >= min_rating]
            filtered_df = filtered_df.sort_values("rating", ascending=False)
        return filtered_df.head(top_n)
    except Exception as e:
        st.error(f"Error getting recommendations: {str(e)}")
        return pd.DataFrame()

# ===============================
# MAIN RECOMMENDATION LOGIC
# ===============================

if st.button("🔍 Find Restaurants"):
    with st.spinner("Finding recommendations..."):
        if method == "Cosine Similarity":
            results = recommend_by_cosine(city, cuisine, min_rating, budget)
        elif method == "K-Means Clustering":
            results = recommend_by_kmeans(city, cuisine, min_rating, budget)
        else:
            results = recommend_filtered(city, cuisine, min_rating, budget)

        if not results.empty:
            st.markdown("### 🏆 Top Recommendations:")
            display_cols = ["name", "city", "cuisine", "rating", "cost", "address"]
            available_cols = [col for col in display_cols if col in results.columns]
            st.dataframe(results[available_cols].reset_index(drop=True))
        else:
            st.warning("No restaurants found matching your criteria. Try relaxing the filters.")

# ===============================
# VISUALIZATION TAB
# ===============================
st.markdown("---")
st.header("📊 Restaurant Data Insights")

tab1, tab2, tab3 = st.tabs(["Top Cuisines", "Top Cities", "Cost Distribution"])

with tab1:
    st.bar_chart(cleaned_df["cuisine"].value_counts().head(10))

with tab2:
    st.bar_chart(cleaned_df["city"].value_counts().head(10))

with tab3:
    st.write("Cost distribution (₹)")
    cost_data = cleaned_df["cost"].dropna()
    cost_bins = pd.cut(cost_data, bins=20)
    cost_counts = cost_bins.value_counts().sort_index()
    cost_counts.index = cost_counts.index.astype(str)
    st.bar_chart(cost_counts)

if not cleaned_df.empty:
    st.markdown("---")
    st.header("📊 Data Overview")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Restaurants", len(cleaned_df))
    with col2:
        st.metric("Cities", cleaned_df['city'].nunique())
    with col3:
        st.metric("Cuisines", cleaned_df['cuisine'].nunique())
