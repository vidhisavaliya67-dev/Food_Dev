import streamlit as st
import pandas as pd
import joblib

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="Food Delivery Time Prediction",
    page_icon="🛵",
    layout="wide"
)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_files():
    model = joblib.load("xgb_best.pkl")
    scaler = joblib.load("standard_scaler.pkl")
    features = joblib.load("feature_columns.pkl")
    return model, scaler, features

try:
    model, scaler, feature_columns = load_files()
except FileNotFoundError:
    st.error(
        "Model files not found! Please keep all 3 .pkl "
        "files in the same folder as app.py."
    )
    st.stop()

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.main {
    background-color: #f5f8ff;
}
h1 {
    color: #163b70;
}
div.stButton > button {
    background-color: #2878f0;
    color: white;
    border-radius: 10px;
    height: 48px;
    width: 100%;
    font-weight: bold;
}
div.stButton > button:hover {
    background-color: #155ac0;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.title("🛵 Food Delivery Time Prediction")
st.write(
    "Predict estimated food delivery time using "
    "Machine Learning and XGBoost."
)
st.divider()

# ---------------- INPUT FORM ----------------
with st.form("delivery_form"):

    st.subheader("📋 Enter Order Details")

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input(
            "Delivery Person Age",
            min_value=18, max_value=60, value=28
        )

        rating = st.number_input(
            "Delivery Person Rating",
            min_value=1.0, max_value=5.0,
            value=4.5, step=0.1
        )

        distance = st.number_input(
            "Distance (km)",
            min_value=0.1, max_value=100.0,
            value=5.0, step=0.1
        )

        hour = st.slider("Order Hour", 0, 23, 14)

        traffic = st.selectbox(
            "Road Traffic Density",
            ["Low", "Medium", "High", "Jam"]
        )

        vehicle_condition = st.selectbox(
            "Vehicle Condition", [0, 1, 2]
        )

    with col2:
        deliveries = st.selectbox(
            "Multiple Deliveries", [0, 1, 2, 3]
        )

        order_type = st.selectbox(
            "Type of Order",
            ["Drinks", "Meal", "Snack", "Other"]
        )

        vehicle_type = st.selectbox(
            "Type of Vehicle",
            ["Electric Scooter", "Motorcycle", "Scooter", "Other"]
        )

        festival = st.selectbox("Festival", ["No", "Yes"])

        city = st.selectbox(
            "City",
            ["Semi-Urban", "Urban", "Other"]
        )

        weather = st.selectbox(
            "Weather",
            ["Fog", "Sandstorms", "Stormy", "Sunny", "Windy", "Other"]
        )

    submitted = st.form_submit_button(
        "🔍 Predict Delivery Time"
    )

# ---------------- PREDICTION ----------------
if submitted:

    # NOTE: These category mappings must match
    # the mappings used in your training notebook.
    traffic_map = {
        "Low": 0,
        "Medium": 1,
        "High": 2,
        "Jam": 3
    }

    row = {
        "Delivery_person_Age": age,
        "Delivery_person_Ratings": rating,
        "distance_km": distance,
        "order_hour": hour,
        "Road_traffic_density": traffic_map[traffic],
        "Vehicle_condition": vehicle_condition,
        "multiple_deliveries": deliveries,

        "Type_of_order_Drinks": int(order_type == "Drinks"),
        "Type_of_order_Meal": int(order_type == "Meal"),
        "Type_of_order_Snack": int(order_type == "Snack"),

        "Type_of_vehicle_electric_scooter":
            int(vehicle_type == "Electric Scooter"),
        "Type_of_vehicle_motorcycle":
            int(vehicle_type == "Motorcycle"),
        "Type_of_vehicle_scooter":
            int(vehicle_type == "Scooter"),

        "Festival_Yes": int(festival == "Yes"),
        "City_Semi-Urban": int(city == "Semi-Urban"),
        "City_Urban": int(city == "Urban"),

        "Weatherconditions_Fog": int(weather == "Fog"),
        "Weatherconditions_Sandstorms":
            int(weather == "Sandstorms"),
        "Weatherconditions_Stormy": int(weather == "Stormy"),
        "Weatherconditions_Sunny": int(weather == "Sunny"),
        "Weatherconditions_Windy": int(weather == "Windy")
    }

    # Keep the exact training feature order
    input_df = pd.DataFrame(
        [[row.get(col, 0) for col in feature_columns]],
        columns=feature_columns
    )

    try:
        input_scaled = scaler.transform(input_df)
        prediction = model.predict(input_scaled)[0]

        st.divider()
        st.subheader("⏱️ Prediction Result")

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            st.metric(
                "Estimated Delivery Time",
                f"{prediction:.1f} minutes"
            )

        with result_col2:
            st.info(
                "This is an estimated time. Actual delivery "
                "time may vary with traffic and weather."
            )

        with st.expander("View entered data"):
            st.dataframe(input_df, use_container_width=True)

    except Exception as e:
        st.error(f"Prediction error: {e}")

# ---------------- FOOTER ----------------
st.divider()
st.caption(
    "Food Delivery Time Prediction | "
    "Machine Learning Project | XGBoost"
)
