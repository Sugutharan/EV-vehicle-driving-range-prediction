"""
app.py
Interactive Streamlit Web Application for EV Driving Range Prediction.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

# Page configuration
st.set_page_config(
	page_title="EV Driving Range Prediction",
	page_icon="⚡",
	layout="wide",
)

MODEL_PATH = os.path.join("models", "best_ev_range_model.joblib")
COMPARISON_PATH = os.path.join("models", "model_comparison.csv")
METADATA_PATH = os.path.join("models", "model_metadata.json")

# Custom CSS for clean cards & typography
st.markdown(
	"""
	<style>
	.prediction-card {
		background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
		padding: 24px;
		border-radius: 14px;
		color: #ffffff;
		text-align: center;
		box-shadow: 0 4px 14px rgba(0, 0, 0, 0.15);
		margin-bottom: 16px;
	}
	.prediction-value {
		font-size: 3rem;
		font-weight: 800;
		color: #00e676;
		margin: 6px 0;
	}
	.prediction-label {
		font-size: 1.05rem;
		letter-spacing: 0.5px;
		color: #d0e2eb;
	}
	</style>
	""",
	unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
	if not os.path.exists(MODEL_PATH):
		return None, None, None
	model = joblib.load(MODEL_PATH)
	comp_df = pd.read_csv(COMPARISON_PATH) if os.path.exists(COMPARISON_PATH) else None
	metadata = {}
	if os.path.exists(METADATA_PATH):
		with open(METADATA_PATH, "r", encoding="utf-8") as f:
			metadata = json.load(f)
	return model, comp_df, metadata


def plot_battery_status(battery_pct: float, battery_capacity: float):
	"""Creates a clean battery SoC status bar visualization."""
	usable_kwh = battery_capacity * (battery_pct / 100.0)
	if battery_pct >= 55:
		bar_color = "#00c853"
		status_text = "Optimal Charge"
	elif battery_pct >= 25:
		bar_color = "#ffb300"
		status_text = "Moderate Charge"
	else:
		bar_color = "#e53935"
		status_text = "Low Battery — Plan Charging"

	fig, ax = plt.subplots(figsize=(6.5, 1.8), dpi=140)
	ax.barh([0], [100], color="#e9ecef", height=0.55, edgecolor="#adb5bd", linewidth=1.2)
	ax.barh([0], [battery_pct], color=bar_color, height=0.55)
	ax.set_xlim(0, 100)
	ax.set_ylim(-0.6, 0.7)
	ax.axis("off")

	ax.text(
		battery_pct / 2 if battery_pct > 18 else 50,
		0,
		f"{battery_pct:.0f}% ({usable_kwh:.1f} / {battery_capacity:.0f} kWh)",
		va="center",
		ha="center",
		fontsize=11,
		fontweight="bold",
		color="#ffffff" if battery_pct > 18 else "#212529",
	)
	ax.set_title(f"Battery Status: {status_text}", fontsize=11, fontweight="bold", loc="left", pad=6)
	plt.tight_layout()
	return fig


def plot_model_comparison(comp_df: pd.DataFrame):
	"""Creates side-by-side RMSE and R² comparison charts across all 4 ML models."""
	fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=140)
	sns.set_style("whitegrid")

	# RMSE (Lower is better)
	sns.barplot(data=comp_df, x="RMSE", y="Model", palette="Blues_r", ax=axes[0])
	axes[0].set_title("Test RMSE (km) — Lower is Better", fontsize=11, fontweight="bold")
	axes[0].set_xlabel("RMSE (km)")
	axes[0].set_ylabel("")
	for container in axes[0].containers:
		axes[0].bar_label(container, fmt="%.2f", padding=3, fontsize=9)
	axes[0].set_xlim(0, comp_df["RMSE"].max() * 1.18)

	# R² Score (Higher is better)
	sns.barplot(data=comp_df, x="R2_Score", y="Model", palette="Greens_d", ax=axes[1])
	axes[1].set_title("Test R² Score — Higher is Better", fontsize=11, fontweight="bold")
	axes[1].set_xlabel("R² Score")
	axes[1].set_ylabel("")
	for container in axes[1].containers:
		axes[1].bar_label(container, fmt="%.4f", padding=3, fontsize=9)
	axes[1].set_xlim(max(0, comp_df["R2_Score"].min() - 0.15), 1.05)

	plt.tight_layout()
	return fig


def main():
	st.title("⚡ EV Driving Range Prediction Dashboard")
	st.caption(
		"Predict remaining Electric Vehicle driving range using battery state, vehicle specs, "
		"driving behavior, and environmental conditions."
	)

	model, comp_df, metadata = load_artifacts()
	if model is None:
		st.error(
			"Trained model not found! Please run `python src/generate_data.py` followed by "
			"`python src/train_model.py` first."
		)
		st.stop()

	st.info(
		f"**Active Model:** `{metadata.get('best_model', 'Trained ML Pipeline')}` | "
		f"**Test R²:** `{metadata.get('test_r2', 'N/A')}` | "
		f"**Test RMSE:** `{metadata.get('test_rmse', 'N/A')} km` — "
		"*Note: Trained on physics-informed simulated EV data.*"
	)

	# Input Layout
	st.subheader("1. Vehicle & Trip Parameters")
	col1, col2, col3 = st.columns(3)

	with col1:
		battery_capacity = st.number_input(
			"Battery Capacity (kWh)", min_value=20.0, max_value=150.0, value=75.0, step=1.0
		)
		battery_pct = st.slider(
			"Current Battery Percentage (%)", min_value=5, max_value=100, value=80, step=1
		)
		vehicle_speed = st.slider(
			"Average Vehicle Speed (km/h)", min_value=15, max_value=130, value=60, step=1
		)

	with col2:
		vehicle_weight = st.number_input(
			"Vehicle Weight (kg)", min_value=1000.0, max_value=3500.0, value=1800.0, step=25.0
		)
		motor_power = st.number_input(
			"Motor Power (kW)", min_value=50.0, max_value=500.0, value=150.0, step=5.0
		)
		ambient_temp = st.slider(
			"Ambient Temperature (°C)", min_value=-15, max_value=45, value=25, step=1
		)

	with col3:
		road_type = st.selectbox("Road Type", options=["Highway", "City", "Mixed"], index=0)
		driving_mode = st.selectbox("Driving Mode", options=["Eco", "Normal", "Sport"], index=0)
		ac_usage = st.radio("Air Conditioning / Heater", options=["Off", "On"], horizontal=True, index=0)

	predict_clicked = st.button("🚀 Predict Remaining Range", type="primary", use_container_width=True)

	# Run prediction on button click or initial load for immediate visual feedback
	input_df = pd.DataFrame([{
		"Battery_Capacity_kWh": float(battery_capacity),
		"Battery_Percentage": float(battery_pct),
		"Vehicle_Speed_kmh": float(vehicle_speed),
		"Vehicle_Weight_kg": float(vehicle_weight),
		"Motor_Power_kW": float(motor_power),
		"Ambient_Temp_C": float(ambient_temp),
		"Road_Type": road_type,
		"Driving_Mode": driving_mode,
		"AC_Usage": ac_usage,
	}])

	if predict_clicked or "has_predicted" not in st.session_state:
		st.session_state["has_predicted"] = True
		predicted_range = float(np.clip(model.predict(input_df)[0], 1.0, 1000.0))

		st.divider()
		st.subheader("2. Prediction & Battery Status")

		res_col1, res_col2 = st.columns([1.1, 1.3])
		with res_col1:
			st.markdown(
				f"""
				<div class="prediction-card">
					<div class="prediction-label">PREDICTED REMAINING DRIVING RANGE</div>
					<div class="prediction-value">{predicted_range:.1f} km</div>
					<div class="prediction-label">
						Mode: {driving_mode} &nbsp;|&nbsp; Road: {road_type} &nbsp;|&nbsp; AC: {ac_usage}
					</div>
				</div>
				""",
				unsafe_allow_html=True,
			)

			usable_energy = battery_capacity * (battery_pct / 100.0)
			est_wh_per_km = (usable_energy * 1000.0) / predicted_range
			m1, m2 = st.columns(2)
			m1.metric("Stored Energy", f"{usable_energy:.1f} kWh")
			m2.metric("Est. Consumption", f"{est_wh_per_km:.0f} Wh/km")

		with res_col2:
			battery_fig = plot_battery_status(battery_pct, battery_capacity)
			st.pyplot(battery_fig)

			if ambient_temp < 5:
				st.warning("Cold ambient temperature reduces battery efficiency and increases heating demand.")
			elif vehicle_speed > 100:
				st.warning("High speed significantly increases aerodynamic drag (cubic relationship with speed).")
			elif driving_mode == "Eco" and ac_usage == "Off":
				st.success("Optimal efficiency configuration: Eco driving mode with HVAC disabled.")

	# Model Comparison Section
	if comp_df is not None:
		st.divider()
		st.subheader("3. Machine Learning Model Performance Comparison")
		comp_fig = plot_model_comparison(comp_df)
		st.pyplot(comp_fig)

		with st.expander("View Detailed Evaluation Metrics Table"):
			st.dataframe(comp_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
	main()
