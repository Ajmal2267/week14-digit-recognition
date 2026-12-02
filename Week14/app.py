import streamlit as st
import joblib
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

st.title("Digit Classifier - Week 14")
st.write("SVM model se handwritten digit pehchano")

model = joblib.load("Week14/digit_pipeline.joblib")

digits = load_digits()
X, y = digits.data, digits.target
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

index = st.slider("Select image", 0, len(X_test)-1, 0)
image = X_test[index].reshape(8, 8)

fig, ax = plt.subplots()
ax.imshow(image, cmap="gray")
ax.axis("off")
st.pyplot(fig)

st.write(f"Recorded label: {y_test[index]}")

if st.button("Predict digit"):
    pred = model.predict([X_test[index]])[0]
    st.success(f"Predicted digit: {pred}")