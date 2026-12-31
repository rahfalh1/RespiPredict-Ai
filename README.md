# RespiPredict-Ai
AI-Based Early Prediction of Seasonal Respiratory Illnesses in Saudi Arabia
Overview
RespiPredict AI is an artificial intelligence research project designed to support the early prediction and analysis of seasonal respiratory illnesses in Saudi Arabia.
The project uses historical influenza surveillance data and weather-related variables to forecast influenza positivity rates over multiple future time horizons.
Project Objectives
* Develop machine learning models to forecast influenza positivity rates.
* Compare different forecasting approaches and identify suitable models.
* Analyze historical seasonal patterns and trends.
* Evaluate prediction performance using time-aware validation.
* Provide an interactive dashboard for exploring forecasts and results.
Dataset
The project uses weekly national influenza surveillance data from the World Health Organization (WHO) FluNet.
Study period: January 2017 – July 2026.
Target variable: Influenza positivity rate.
Additional features: Weather-related variables, including temperature and relative humidity.
The project focuses on aggregated national-level data rather than individual patient records.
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
The project investigates multiple forecasting approaches, including:
* Random Forest
* LightGBM
* Ridge and ElasticNet
* HistGradientBoosting
* LSTM
* ARIMA and SARIMAX
* Ensemble models
* Naive forecasting baselines
Forecasting Horizons
The system evaluates forecasts across three horizons:
* 1 week ahead
* 2 weeks ahead
* 4 weeks ahead
Model Evaluation
Model performance is assessed using:
* Mean Absolute Error (MAE)
* Root Mean Squared Error (RMSE)
* Forecast skill compared with the persistence baseline
* Time-based validation and rolling-origin evaluation
Model selection is performed using validation data, while the test period is reserved for final evaluation.
Best Selected Models
Forecast Horizon	Selected Model
1 Week	Random Forest
2 Weeks	Ensemble
4 Weeks	SARIMAX
Dashboard
The project includes a Streamlit dashboard intended to support interactive exploration of forecasts and model outputs.
Technologies
* Python
* Pandas
* NumPy
* Scikit-learn
* LightGBM
* Statsmodels
* PyTorch
* Streamlit
* Matplotlib
* Plotly
Project Scope and Limitations
RespiPredict AI is an academic research prototype. It is intended to support forecasting research and analysis and is not a replacement for official public-health surveillance or clinical decision-making.
Future Work
* Improve forecasting performance with additional data.
* Expand the analysis to other respiratory illnesses.
* Improve dashboard functionality.
* Explore additional forecasting and ensemble approaches.
Repository
GitHub: https://github.com/rahfalh1/RespiPredict-Ai
 
⸻
 
Developed as a Graduation Project
