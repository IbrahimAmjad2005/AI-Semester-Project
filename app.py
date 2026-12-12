"""
Vehicle CO2 Emissions Prediction System — Streamlit Web Application
COMSATS University Islamabad, Abbottabad Campus | BCS 4B | AI Lab Final Examination
"""

from pathlib import Path
import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Vehicle CO2 Emissions Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = Path(__file__).resolve().parent / "model.pkl"

MAKE_OPTIONS = [
    "ACURA", "ALFA ROMEO", "ASTON MARTIN", "AUDI", "BENTLEY", "BMW", "BUGATTI",
    "BUICK", "CADILLAC", "CHEVROLET", "CHRYSLER", "DODGE", "FIAT", "FORD",
    "GENESIS", "GMC", "HONDA", "HYUNDAI", "INFINITI", "JAGUAR", "JEEP", "KIA",
    "LAMBORGHINI", "LAND ROVER", "LEXUS", "LINCOLN", "MASERATI", "MAZDA",
    "MERCEDES-BENZ", "MINI", "MITSUBISHI", "NISSAN", "PORSCHE", "RAM",
    "ROLLS-ROYCE", "SCION", "SMART", "SRT", "SUBARU", "TOYOTA", "VOLKSWAGEN",
    "VOLVO",
]

VEHICLE_CLASS_OPTIONS = [
    "COMPACT", "FULL-SIZE", "MID-SIZE", "MINICOMPACT", "MINIVAN",
    "PICKUP TRUCK - SMALL", "PICKUP TRUCK - STANDARD",
    "SPECIAL PURPOSE VEHICLE", "STATION WAGON - MID-SIZE",
    "STATION WAGON - SMALL", "SUBCOMPACT", "SUV - SMALL", "SUV - STANDARD",
    "TWO-SEATER", "VAN - CARGO", "VAN - PASSENGER",
]

TRANSMISSION_OPTIONS = [
    "A4", "A5", "A6", "A7", "A8", "A9", "A10",
    "AM5", "AM6", "AM7", "AM8", "AM9",
    "AS4", "AS5", "AS6", "AS7", "AS8", "AS9", "AS10",
    "AV", "AV6", "AV7", "AV8", "AV10",
    "M5", "M6", "M7",
]

FUEL_TYPE_LABELS = {
    "X": "X — Regular Gasoline",
    "Z": "Z — Premium Gasoline",
    "D": "D — Diesel",
    "E": "E — Ethanol (E85)",
    "N": "N — Natural Gas",
}

EXPECTED_COLUMNS = [
    "Make",
    "Vehicle Class",
    "Engine Size(L)",
    "Cylinders",
    "Transmission",
    "Fuel Type",
    "Fuel Consumption City (L/100 km)",
    "Fuel Consumption Hwy (L/100 km)",
    "Fuel Consumption Comb (L/100 km)",
    "Fuel Consumption Comb (mpg)",
    "City_Hwy_Fuel_Ratio",
    "Displacement_Per_Cylinder",
]


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the exact same row-wise feature engineering used during training."""
    engineered = df.copy()
    engineered["City_Hwy_Fuel_Ratio"] = (
        engineered["Fuel Consumption City (L/100 km)"]
        / engineered["Fuel Consumption Hwy (L/100 km)"]
    )
    engineered["Displacement_Per_Cylinder"] = (
        engineered["Engine Size(L)"] / engineered["Cylinders"]
    )
    return engineered[EXPECTED_COLUMNS]


@st.cache_resource
def load_model():
    """Load the serialized Scikit-learn preprocessing + regression pipeline."""
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def classify_emission_band(co2_g_km: float) -> tuple[str, str, str]:
    """Return emission band label, hex color, and plain-English interpretation."""
    if co2_g_km < 180:
        return (
            "Low Emissions (Eco-Friendly)",
            "#10B981",
            "This vehicle produces relatively low tailpipe CO2 compared to the dataset average (250.6 g/km), making it suitable for fuel-efficient urban and highway commuting.",
        )
    if co2_g_km <= 275:
        return (
            "Moderate Emissions (Average Fleet)",
            "#F59E0B",
            "This vehicle sits near the mainstream passenger fleet range (dataset median ~246 g/km). Fuel type and combined L/100 km consumption are the primary drivers.",
        )
    return (
        "High Emissions (Heavy / Performance)",
        "#EF4444",
        "This vehicle emits above-average tailpipe CO2 (>275 g/km), typically associated with larger engine displacement, more cylinders, or higher fuel consumption.",
    )


def render_gauge(predicted_co2: float, band_color: str) -> go.Figure:
    """Create a clean Plotly gauge chart comparing prediction against fleet bounds."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=round(predicted_co2, 1),
            delta={"reference": 250.6, "increasing": {"color": "#EF4444"}, "decreasing": {"color": "#10B981"}},
            number={"suffix": " g/km", "font": {"size": 34}},
            title={"text": "Predicted CO2 Emissions vs. Fleet Mean (250.6 g/km)", "font": {"size": 15}},
            gauge={
                "axis": {"range": [80, 540]},
                "bar": {"color": band_color},
                "steps": [
                    {"range": [80, 180], "color": "rgba(16, 185, 129, 0.18)"},
                    {"range": [180, 275], "color": "rgba(245, 158, 11, 0.18)"},
                    {"range": [275, 540], "color": "rgba(239, 68, 68, 0.18)"},
                ],
                "threshold": {
                    "line": {"color": "#1E293B", "width": 3},
                    "thickness": 0.75,
                    "value": 250.6,
                },
            },
        )
    )
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=55, b=15))
    return fig


def main():
    st.markdown(
        """
        <style>
        .main-header {
            padding: 1.25rem 1.5rem;
            border-radius: 12px;
            background: linear-gradient(135deg, #0F172A 0%, #1E3A5F 100%);
            color: #F8FAFC;
            margin-bottom: 1.2rem;
        }
        .main-header h1 { margin: 0; font-size: 1.9rem; }
        .main-header p { margin: 0.45rem 0 0 0; color: #CBD5E1; font-size: 0.98rem; }
        .result-card {
            padding: 1.25rem;
            border-radius: 12px;
            border: 1px solid #E2E8F0;
            background-color: #F8FAFC;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="main-header">
            <h1>🚗 Vehicle CO2 Emissions Prediction System</h1>
            <p>End-to-End Supervised Machine Learning Pipeline (COMSATS University Islamabad, Abbottabad Campus — BCS 4B AI Lab)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write(
        "Predict a vehicle's tailpipe carbon dioxide emissions (**g/km**) from its specifications and fuel consumption ratings "
        "using our tuned **Random Forest Regressor** trained on the Kaggle *CO2 Emission by Vehicles* dataset."
    )

    model = load_model()
    if model is None:
        st.error(
            f"Saved model file `{MODEL_PATH.name}` was not found. "
            "Please run `YourRegNo_FinalLab.ipynb` through Task 14 to generate `model.pkl`."
        )
        st.stop()

    with st.sidebar:
        st.header("About This App")
        st.info(
            "**Model:** Tuned Random Forest Regressor\n\n"
            "**Preprocessing:** Scikit-learn `ColumnTransformer` (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) inside a unified `Pipeline`.\n\n"
            "**Target:** `CO2 Emissions(g/km)`"
        )
        st.subheader("Fuel Type Legend")
        st.caption(
            "- **X**: Regular Gasoline\n"
            "- **Z**: Premium Gasoline\n"
            "- **D**: Diesel\n"
            "- **E**: Ethanol (E85)\n"
            "- **N**: Natural Gas"
        )
        st.divider()
        st.subheader("Route Trip Carbon Estimator")
        st.caption("Connects to the original Route & Fuel Cost project (`calculate_expenses`).")
        trip_distance_km = st.number_input(
            "Planned Trip Distance (km)", min_value=0.0, max_value=5000.0, value=120.0, step=10.0
        )
        fuel_price_pkr = st.number_input(
            "Fuel Price (PKR/L)", min_value=0.0, max_value=1000.0, value=260.0, step=5.0
        )

    st.subheader("1. Vehicle Specifications & Fuel Ratings")
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            make = st.selectbox("Make (Manufacturer)", options=MAKE_OPTIONS, index=MAKE_OPTIONS.index("TOYOTA"))
            vehicle_class = st.selectbox(
                "Vehicle Class", options=VEHICLE_CLASS_OPTIONS, index=VEHICLE_CLASS_OPTIONS.index("COMPACT")
            )
            transmission = st.selectbox(
                "Transmission", options=TRANSMISSION_OPTIONS, index=TRANSMISSION_OPTIONS.index("AS6")
            )
            fuel_type_display = st.selectbox(
                "Fuel Type",
                options=list(FUEL_TYPE_LABELS.values()),
                index=list(FUEL_TYPE_LABELS.keys()).index("X"),
            )
            fuel_type = fuel_type_display.split(" — ")[0].strip()

        with col2:
            engine_size = st.number_input(
                "Engine Size (L)", min_value=0.5, max_value=9.0, value=2.0, step=0.1, format="%.1f"
            )
            cylinders = st.slider("Cylinders", min_value=3, max_value=16, value=4, step=1)
            fuel_city = st.number_input(
                "Fuel Consumption City (L/100 km)", min_value=2.0, max_value=35.0, value=9.5, step=0.1, format="%.1f"
            )

        with col3:
            fuel_hwy = st.number_input(
                "Fuel Consumption Hwy (L/100 km)", min_value=2.0, max_value=25.0, value=7.0, step=0.1, format="%.1f"
            )
            fuel_comb = st.number_input(
                "Fuel Consumption Comb (L/100 km)", min_value=2.0, max_value=30.0, value=8.4, step=0.1, format="%.1f"
            )
            fuel_comb_mpg = st.number_input(
                "Fuel Consumption Comb (mpg)", min_value=5, max_value=80, value=34, step=1
            )

        submitted = st.form_submit_button("Predict CO2 Emissions", type="primary", use_container_width=True)

    if submitted:
        # Friendly domain validation before running inference
        validation_errors = []
        if engine_size <= 0 or cylinders <= 0:
            validation_errors.append("Engine size and cylinder count must be greater than zero.")
        if fuel_city <= 0 or fuel_hwy <= 0 or fuel_comb <= 0 or fuel_comb_mpg <= 0:
            validation_errors.append("All fuel consumption metrics must be positive numbers.")

        if validation_errors:
            for err in validation_errors:
                st.error(err)
            st.stop()

        expected_comb = 0.55 * fuel_city + 0.45 * fuel_hwy
        if abs(fuel_comb - expected_comb) > 3.5:
            st.warning(
                f"Note: Combined fuel consumption ({fuel_comb:.1f} L/100 km) differs noticeably from the standard "
                f"55% city / 45% highway weighted average ({expected_comb:.1f} L/100 km). Prediction proceeds with your entered values."
            )

        raw_input = pd.DataFrame(
            [
                {
                    "Make": str(make).strip().upper(),
                    "Vehicle Class": str(vehicle_class).strip().upper(),
                    "Engine Size(L)": float(engine_size),
                    "Cylinders": int(cylinders),
                    "Transmission": str(transmission).strip().upper(),
                    "Fuel Type": str(fuel_type).strip().upper(),
                    "Fuel Consumption City (L/100 km)": float(fuel_city),
                    "Fuel Consumption Hwy (L/100 km)": float(fuel_hwy),
                    "Fuel Consumption Comb (L/100 km)": float(fuel_comb),
                    "Fuel Consumption Comb (mpg)": int(fuel_comb_mpg),
                }
            ]
        )

        model_input = add_engineered_features(raw_input)

        try:
            predicted_co2 = float(model.predict(model_input)[0])
        except Exception as exc:
            st.error(f"Prediction failed due to an unexpected input error: {exc}")
            st.stop()

        band_label, band_color, explanation = classify_emission_band(predicted_co2)

        st.subheader("2. Prediction Results")
        res_col1, res_col2 = st.columns([1.15, 1.35])

        with res_col1:
            st.metric(
                label="Predicted Tailpipe CO2 Emissions",
                value=f"{predicted_co2:.1f} g/km",
                delta=f"{predicted_co2 - 250.6:+.1f} g/km vs. dataset mean",
                delta_color="inverse",
            )
            st.markdown(
                f"<div class='result-card'>"
                f"<strong style='color:{band_color}; font-size:1.08rem;'>{band_label}</strong><br><br>"
                f"{explanation}"
                f"</div>",
                unsafe_allow_html=True,
            )

            if trip_distance_km > 0:
                trip_co2_kg = (predicted_co2 * trip_distance_km) / 1000.0
                trip_fuel_liters = (fuel_comb / 100.0) * trip_distance_km
                trip_fuel_cost = trip_fuel_liters * fuel_price_pkr
                st.markdown("#### Trip Impact Summary")
                t1, t2, t3 = st.columns(3)
                t1.metric("Trip CO2", f"{trip_co2_kg:.2f} kg")
                t2.metric("Fuel Needed", f"{trip_fuel_liters:.2f} L")
                t3.metric("Est. Fuel Cost", f"PKR {trip_fuel_cost:,.0f}")

        with res_col2:
            st.plotly_chart(render_gauge(predicted_co2, band_color), use_container_width=True)

        with st.expander("Inspect Engineered Features & Model Input DataFrame"):
            st.dataframe(model_input, use_container_width=True)


if __name__ == "__main__":
    main()
