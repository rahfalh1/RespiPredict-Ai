# RespiPredict-Ai
AI-Based Early Prediction of Seasonal Respiratory Illnesses in Saudi Arabia
Overview
RespiPredict AI is an artificial intelligence research project designed to support the early prediction and analysis of seasonal respiratory illnesses in Saudi Arabia.
The project uses historical influenza surveillance data combined with weather-related variables to forecast influenza positivity rates across multiple future time horizons.
The system aims to support data-driven public health analysis through machine learning models, forecasting techniques, and an interactive dashboard.
Project Objectives
* Develop machine learning models to forecast influenza positivity rates.
* Compare different forecasting approaches and identify suitable models.
* Analyze historical seasonal patterns and trends.
* Evaluate prediction performance using time-aware validation techniques.
* Provide an interactive dashboard for exploring forecasts and model results.
Dataset
The project uses weekly national influenza surveillance data obtained from the World Health Organization (WHO) FluNet.
Dataset Details:
* Study Period: January 2017 – July 2026.
* Target Variable: Influenza positivity rate.
* Additional Features: Weather-related variables, including temperature and relative humidity.
* Data Level: Aggregated national-level surveillance data.
The project focuses on national-level forecasting rather than individual patient records.
Methodology
The project follows these main stages:
1. Data collection and preparation.
2. Data cleaning and preprocessing.
3. Weather data integration and missing-value handling.
4. Feature engineering.
5. Time-based model training and validation.
6. Model evaluation and comparison.
7. Forecast generation and dashboard visualization.
Machine Learning Models
The project investigates and compares multiple forecasting approaches:
* Random Forest
* LightGBM
* Ridge Regression
* ElasticNet
* HistGradientBoosting
* Long Short-Term Memory (LSTM)
* ARIMA
* SARIMAX
* Ensemble Models
* Naive Forecasting Baselines
Forecasting Horizons
The system evaluates influenza positivity rate forecasts across three future horizons:
Forecast Horizon	Description
1 Week Ahead	Predicting the following week
2 Weeks Ahead	Predicting two weeks ahead
4 Weeks Ahead	Predicting four weeks ahead
Model Evaluation
Model performance is assessed using the following metrics and evaluation approaches:
* Mean Absolute Error (MAE).
* Root Mean Squared Error (RMSE).
* Forecast Skill compared with the persistence baseline.
* Time-based validation.
* Rolling-origin evaluation.
Model selection is performed using validation data, while the test period is reserved for final performance evaluation.
Best Selected Models
The selected forecasting models for each prediction horizon are:
Forecast Horizon	Selected Model
1 Week Ahead	Random Forest
2 Weeks Ahead	Ensemble
4 Weeks Ahead	SARIMAX
Dashboard
RespiPredict AI includes an interactive dashboard developed using Streamlit.
The dashboard is designed to support the exploration of influenza forecasts, historical trends, and model performance across different forecasting horizons.
Dashboard Screenshots
Dashboard Overview
Forecast Visualization
Model Performance Comparison
Technologies
The project was developed using the following technologies and libraries:
* Programming Language: Python
* Data Processing: Pandas, NumPy
* Machine Learning: Scikit-learn, LightGBM
* Statistical Modeling: Statsmodels
* Deep Learning: PyTorch
* Dashboard Development: Streamlit
* Data Visualization: Matplotlib, Plotly
Project Scope and Limitations
RespiPredict AI is an academic research prototype developed for forecasting and analyzing seasonal respiratory illness trends in Saudi Arabia.
The system focuses on aggregated national-level influenza surveillance data and is intended to support forecasting research and public health analysis.
It is not intended to replace official public health surveillance systems, clinical diagnosis, or medical decision-making.
Future Work
Potential future improvements include:
* Improving forecasting performance through additional data sources.
* Expanding the analysis to other respiratory illnesses.
* Enhancing dashboard functionality and visualization.
* Exploring additional forecasting and ensemble approaches.
* Integrating more environmental and epidemiological variables.
Repository
GitHub: https://github.com/rahfalh1/RespiPredict-Ai
 
⸻
 
Developed as a Graduation Project
