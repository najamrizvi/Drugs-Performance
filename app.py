import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px

from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------
st.set_page_config(
    page_title="Polynomial Regression Dashboard",
    page_icon="📊",
    layout="wide"
)

# ---------------------------------------------------
# TITLE
# ---------------------------------------------------
st.title("📊 Polynomial Regression Dashboard")
st.markdown("Interactive Polynomial Regression with Charts and Predictions")

# ---------------------------------------------------
# LOAD DATA
# ---------------------------------------------------
@st.cache_data

def load_data():
    return pd.read_csv("Drugs_Performance.csv")

try:
    df = load_data()
except Exception as e:
    st.error(f"Error loading CSV file: {e}")
    st.stop()

# ---------------------------------------------------
# DATASET PREVIEW
# ---------------------------------------------------
st.subheader("📁 Dataset Preview")
st.dataframe(df, use_container_width=True)

# ---------------------------------------------------
# NUMERIC COLUMNS
# ---------------------------------------------------
numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

if len(numeric_cols) < 2:
    st.error("Dataset must contain at least two numeric columns.")
    st.stop()

# ---------------------------------------------------
# SIDEBAR SETTINGS
# ---------------------------------------------------
st.sidebar.header("⚙️ Settings")

feature_col = st.sidebar.selectbox(
    "Select Feature (X)",
    numeric_cols,
    index=0
)

target_col = st.sidebar.selectbox(
    "Select Target (Y)",
    numeric_cols,
    index=1
)

poly_degree = st.sidebar.slider(
    "Polynomial Degree",
    min_value=1,
    max_value=10,
    value=3
)

# ---------------------------------------------------
# PREPARE DATA
# ---------------------------------------------------
X = df[[feature_col]].values
y = df[target_col].values

# Remove missing values
mask = ~np.isnan(X).flatten() & ~np.isnan(y)
X = X[mask]
y = y[mask]

# ---------------------------------------------------
# POLYNOMIAL REGRESSION
# ---------------------------------------------------
poly = PolynomialFeatures(degree=poly_degree)
X_poly = poly.fit_transform(X)

model = LinearRegression()
model.fit(X_poly, y)

y_pred = model.predict(X_poly)

# ---------------------------------------------------
# METRICS
# ---------------------------------------------------
mse = mean_squared_error(y, y_pred)
r2 = r2_score(y, y_pred)

st.subheader("📈 Model Performance")

col1, col2 = st.columns(2)

with col1:
    st.metric("Mean Squared Error", f"{mse:.4f}")

with col2:
    st.metric("R² Score", f"{r2:.4f}")

# ---------------------------------------------------
# REGRESSION PLOT
# ---------------------------------------------------
st.subheader("📉 Polynomial Regression Curve")

fig, ax = plt.subplots(figsize=(10, 6))

ax.scatter(X, y, color="blue", label="Actual Data")

X_grid = np.linspace(X.min(), X.max(), 500).reshape(-1, 1)
X_grid_poly = poly.transform(X_grid)
y_grid_pred = model.predict(X_grid_poly)

ax.plot(
    X_grid,
    y_grid_pred,
    color="red",
    linewidth=3,
    label="Regression Curve"
)

ax.set_xlabel(feature_col)
ax.set_ylabel(target_col)
ax.legend()

st.pyplot(fig)

# ---------------------------------------------------
# RESULTS DATAFRAME
# ---------------------------------------------------
results_df = pd.DataFrame({
    feature_col: X.flatten(),
    "Actual": y,
    "Predicted": y_pred
})

# ---------------------------------------------------
# ACTUAL VS PREDICTED
# ---------------------------------------------------
st.subheader("🔍 Actual vs Predicted")

fig2 = px.line(
    results_df.sort_values(by=feature_col),
    x=feature_col,
    y=["Actual", "Predicted"],
    markers=True,
    title="Actual vs Predicted"
)

st.plotly_chart(fig2, use_container_width=True)

# ---------------------------------------------------
# RESIDUAL PLOT
# ---------------------------------------------------
st.subheader("📌 Residual Plot")

residuals = y - y_pred

fig3 = px.scatter(
    x=y_pred,
    y=residuals,
    labels={"x": "Predicted", "y": "Residuals"},
    title="Residual Analysis"
)

fig3.add_hline(y=0)

st.plotly_chart(fig3, use_container_width=True)

# ---------------------------------------------------
# HISTOGRAM
# ---------------------------------------------------
st.subheader("📊 Distribution Chart")

fig4 = px.histogram(
    df,
    x=target_col,
    nbins=20,
    title=f"Distribution of {target_col}"
)

st.plotly_chart(fig4, use_container_width=True)

# ---------------------------------------------------
# CORRELATION HEATMAP
# ---------------------------------------------------
st.subheader("🔥 Correlation Heatmap")

corr = df[numeric_cols].corr()

fig5 = px.imshow(
    corr,
    text_auto=True,
    title="Correlation Matrix"
)

st.plotly_chart(fig5, use_container_width=True)

# ---------------------------------------------------
# SCATTER PLOT
# ---------------------------------------------------
st.subheader("📍 Scatter Plot")

fig6 = px.scatter(
    df,
    x=feature_col,
    y=target_col,
    title="Feature vs Target"
)

st.plotly_chart(fig6, use_container_width=True)

# ---------------------------------------------------
# BOX PLOT
# ---------------------------------------------------
st.subheader("📦 Box Plot")

fig7 = px.box(
    df,
    y=target_col,
    title=f"Box Plot of {target_col}"
)

st.plotly_chart(fig7, use_container_width=True)

# ---------------------------------------------------
# PREDICTION SECTION
# ---------------------------------------------------
st.subheader("🧠 Make Prediction")

user_input = st.number_input(
    f"Enter value for {feature_col}",
    value=float(np.mean(X))
)

input_array = np.array([[user_input]])
input_poly = poly.transform(input_array)
prediction = model.predict(input_poly)

st.success(f"Predicted {target_col}: {prediction[0]:.2f}")

# ---------------------------------------------------
# DOWNLOAD RESULTS
# ---------------------------------------------------
st.subheader("⬇️ Download Results")

csv = results_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Predictions CSV",
    data=csv,
    file_name="predictions.csv",
    mime="text/csv"
)

# ---------------------------------------------------
# FOOTER
# ---------------------------------------------------
st.markdown("---")
st.markdown("Developed with Streamlit 🚀")