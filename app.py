import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# Load files
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
feature_order = joblib.load("features.pkl")
selected_features = joblib.load("selected_features.pkl")

tab1, tab2 = st.tabs(["🔮 Prediction", "📊 Analysis"])

with tab2:
    st.header("📊 Crop Yield Analysis")

    # Load dataset
    df_yield = pd.read_csv("data/yield.csv")

    # Preprocess
    df_yield = df_yield.rename(columns={"Value": "hg/ha_yield"})
    df_yield = df_yield.drop([
        'Year Code','Element Code','Element',
        'Area Code','Domain Code','Domain',
        'Unit','Item Code'
    ], axis=1, errors='ignore')

    # --- Sidebar Filters ---
    st.subheader("🔍 Filters")

    countries = df_yield["Area"].unique()
    items = df_yield["Item"].unique()

    selected_country = st.selectbox("Select Country", ["All"] + list(countries))
    selected_item = st.selectbox("Select Crop", ["All"] + list(items))

    # Apply filters
    filtered_df = df_yield.copy()

    if selected_country != "All":
        filtered_df = filtered_df[filtered_df["Area"] == selected_country]

    if selected_item != "All":
        filtered_df = filtered_df[filtered_df["Item"] == selected_item]

    # --- Graph 1: Yield Trend ---
    st.subheader("📈 Yield Trend Over Years")

    yield_year = filtered_df.groupby('Year')['hg/ha_yield'].mean()


    fig1, ax1 = plt.subplots()
    ax1.plot(yield_year.index, yield_year.values)

    ax1.set_xlabel("Year")
    ax1.set_ylabel("Yield (hg/ha)")
    ax1.set_title("Yield Trend")

    st.pyplot(fig1)

    # --- Graph 2: Top Countries by Yield ---
    st.subheader("🌍 Top Countries by Yield")

    top_countries = (
        df_yield.groupby("Area")["hg/ha_yield"]
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )

    fig2, ax2 = plt.subplots()
    top_countries.plot(kind="barh", ax=ax2)

    ax2.set_xlabel("Yield")
    ax2.set_ylabel("Country")
    ax2.set_title("Top 10 Countries")

    st.pyplot(fig2)

    # --- Graph 3: Data Preview ---
    st.subheader("📄 Data Preview")
    st.dataframe(filtered_df.head(50))

with tab1:
    st.title("🌾 Crop Yield Prediction App")
    # User Inputs
    rainfall = st.number_input("Rainfall (mm/year)", value=1500.0)
    temperature = st.number_input("Temperature (°C)", value=25.0)
    pesticides = st.number_input("Pesticides (tonnes)", value=1000.0)

    item = st.text_input("Crop (e.g., Potatoes)")
    country = st.text_input("Country (e.g., India)")


    if st.button("Predict Yield"):

        # Create empty template
        input_df = pd.DataFrame(0, index=[0], columns=feature_order)

        # Fill numeric values
        input_df["average_rain_fall_mm_per_year"] = rainfall
        input_df["pesticides_tonnes"] = pesticides
        input_df["avg_temp"] = temperature

        # One-hot encoding
        item_col = f"Item_{item}"
        country_col = f"Country_{country}"

        if item_col in input_df.columns:
            input_df[item_col] = 1
        else:
            st.warning(f"{item} not found in training data")

        if country_col in input_df.columns:
            input_df[country_col] = 1
        else:
            st.warning(f"{country} not found in training data")

        # Scale
        scaled = scaler.transform(input_df)
        scaled_df = pd.DataFrame(scaled, columns=feature_order)

        # Select features used by model
        model_input = scaled_df[model.feature_names_in_]

        # Prediction
        prediction = model.predict(model_input)

        st.success(f"Predicted Yield: {prediction[0]:.2f} hg/ha")