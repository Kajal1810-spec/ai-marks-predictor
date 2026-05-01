import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

# Page settings
st.set_page_config(page_title="AI Marks Predictor", layout="centered")

# Title
st.title("📊 AI Marks Predictor using Gradient Descent")
st.markdown("### 🎓 Real Dataset Machine Learning Demo")

# Load dataset (MAKE SURE FILE NAME IS CORRECT)
data = pd.read_csv("student_scores.csv")

# Extract values
x = data['Hours'].values
y = data['Scores'].values

# Show dataset
st.write("### 📋 Dataset from Kaggle")
st.dataframe(data)

# Controls
st.write("### ⚙️ Model Controls")

learning_rate = st.slider("Learning Rate", 0.001, 0.1, 0.01)
epochs = st.slider("Iterations", 10, 500, 100)

# Initialize parameters
m = 0
c = 0

errors = []

# Gradient Descent Training
for i in range(epochs):
    y_pred = m * x + c
    
    error = np.mean((y - y_pred) ** 2)
    errors.append(error)

    dm = (-2 / len(x)) * np.sum(x * (y - y_pred))
    dc = (-2 / len(x)) * np.sum(y - y_pred)

    m -= learning_rate * dm
    c -= learning_rate * dc

# Prediction section
st.write("### 📚 Prediction")

hours = st.slider("Select Study Hours", float(min(x)), float(max(x)), float(min(x)))

prediction = m * hours + c

st.subheader(f"🎯 Predicted Marks: {round(prediction, 2)}")

# Model equation
st.info(f"Model Equation: y = {round(m,2)}x + {round(c,2)}")

# Error display
st.write(f"📉 Final Error: {round(errors[-1], 4)}")

# Graph: Best Fit Line
st.write("### 📈 Best Fit Line")

fig1, ax1 = plt.subplots()
ax1.scatter(x, y)
ax1.plot(x, m * x + c)
ax1.set_xlabel("Study Hours")
ax1.set_ylabel("Marks")
ax1.set_title("Linear Regression Fit")

st.pyplot(fig1)

# Graph: Error Reduction
st.write("### 📉 Error Reduction Over Iterations")

fig2, ax2 = plt.subplots()
ax2.plot(errors)
ax2.set_xlabel("Iterations")
ax2.set_ylabel("Error")
ax2.set_title("Convergence of Gradient Descent")

st.pyplot(fig2)

# Footer
st.success("✅ Model trained using Gradient Descent")

# Fun UI
st.balloons()