
import streamlit as st
import joblib
import pandas as pd

model = joblib.load('best_model.joblib')
scaler = joblib.load('scaler.joblib')

st.title('Breast Cancer Prediction')

radius_mean = st.number_input('radius_mean', value=14.0)
texture_mean = st.number_input('texture_mean', value=19.0)
perimeter_mean = st.number_input('perimeter_mean', value=91.0)
area_mean = st.number_input('area_mean', value=654.0)
smoothness_mean = st.number_input('smoothness_mean', value=0.09)
compactness_mean = st.number_input('compactness_mean', value=0.10)
concavity_mean = st.number_input('concavity_mean', value=0.08)
concave_points_mean = st.number_input('concave_points_mean', value=0.04)
symmetry_mean = st.number_input('symmetry_mean', value=0.18)
fractal_dimension_mean = st.number_input('fractal_dimension_mean', value=0.06)

if st.button('Predict'):
    data = [[radius_mean, texture_mean, perimeter_mean, area_mean, smoothness_mean, compactness_mean, concavity_mean, concave_points_mean, symmetry_mean, fractal_dimension_mean] + [0]*20]
    data_scaled = scaler.transform(data)
    pred = model.predict(data_scaled)
    st.success(f'Prediction: {pred[0]}')
