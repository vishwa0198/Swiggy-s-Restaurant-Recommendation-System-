import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import OneHotEncoder
import os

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
    try:
        df = pd.read_csv(r"encoded_data.csv", dtype=np.float32)
        return df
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
encoded_df = load_encoded()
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

col1, col2, col3 = st.columns(3)
with col1:
    cities = ["Any"] + sorted(cleaned_df['city'].dropna().unique().tolist())
    city = st.selectbox("Select City", options=cities)

with col2:
    cuisines = ["Any"] + sorted(cleaned_df['cuisine'].dropna().unique().tolist())
    cuisine = st.selectbox("Select Cuisine", options=cuisines)

with col3:
    budget = st.number_input("Budget (₹)", min_value=0, value=500, step=50)

method = st.radio("Choose Recommendation Method", ["Cosine Similarity", "K-Means Clustering"])

# ===============================
# HELPER FUNCTIONS
# ===============================

def encode_user_input(city, cuisine):
    """Encode user input using the simplified encoder"""
    try:
        # Handle category mappings if they exist
        if os.path.exists("category_mappings.pkl"):
            mappings = joblib.load("category_mappings.pkl")
            city_top = mappings.get("city_top", [])
            cuisine_top = mappings.get("cuisine_top", [])
            
            city_val = city if city in city_top else "Other"
            cuisine_val = cuisine if cuisine in cuisine_top else "Other"
            
            input_df = pd.DataFrame([{"city_limited": city_val, "cuisine_limited": cuisine_val}])
            return encoder.transform(input_df)
        else:
            # Simple city/cuisine encoding
            city_val = city if city != "Any" else "Unknown"
            cuisine_val = cuisine if cuisine != "Any" else "Unknown"
            
            input_df = pd.DataFrame([{"city": city_val, "cuisine": cuisine_val}])
            return encoder.transform(input_df)
    
    except Exception as e:
        st.error(f"Error encoding input: {str(e)}")
        return None

def recommend_by_cosine(encoded_user, top_n=10):
    """Recommends restaurants using cosine similarity"""
    sim_scores = cosine_similarity(encoded_user, encoded_df)[0]
    top_indices = np.argsort(sim_scores)[::-1][:top_n]
    return cleaned_df.iloc[top_indices]

def recommend_by_kmeans(encoded_user, top_n=10):
    """Recommends restaurants using K-Means clustering"""
    if not kmeans_model:
        st.warning("K-Means model not found. Run recommendation_engine.py first.")
        return pd.DataFrame()

    kmeans, scaler_model = kmeans_model
    encoded_scaled = scaler_model.transform(encoded_df)
    encoded_user_scaled = scaler_model.transform(encoded_user)

    user_cluster = kmeans.predict(encoded_user_scaled)[0]
    cluster_indices = np.where(kmeans.labels_ == user_cluster)[0]

    cluster_restaurants = cleaned_df.iloc[cluster_indices]
    cluster_restaurants = cluster_restaurants.sort_values(by="rating", ascending=False).head(top_n)
    return cluster_restaurants

def get_recommendations(city, cuisine, top_n=10):
    """Get recommendations using simple filtering"""
    try:
        filtered_df = cleaned_df.copy()
        
        if city != "Any":
            filtered_df = filtered_df[filtered_df['city'].str.contains(city, case=False, na=False)]
        
        if cuisine != "Any":
            filtered_df = filtered_df[filtered_df['cuisine'].str.contains(cuisine, case=False, na=False)]
        
        if 'rating' in filtered_df.columns:
            filtered_df = filtered_df.sort_values('rating', ascending=False)
        
        return filtered_df.head(top_n)
    
    except Exception as e:
        st.error(f"Error getting recommendations: {str(e)}")
        return pd.DataFrame()

# ===============================
# MAIN RECOMMENDATION LOGIC
# ===============================

if st.button("🔍 Find Restaurants"):
    with st.spinner("Finding recommendations..."):
        results = get_recommendations(city, cuisine)
        
        if not results.empty:
            st.markdown("### 🏆 Top Recommendations:")
            display_cols = ["name", "city", "cuisine", "rating", "cost"]
            available_cols = [col for col in display_cols if col in results.columns]
            st.dataframe(results[available_cols].reset_index(drop=True))
        else:
            st.warning("No restaurants found matching your criteria!")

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
    st.write("Average cost distribution (₹)")
    st.line_chart(cleaned_df["cost"])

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
