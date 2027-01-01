# RespiPredict-Ai

AI-Based Early Prediction of Seasonal Respiratory Illnesses in Saudi Arabia

Overview

RespiPredict-AI is an artificial intelligence research project focused on the early prediction and analysis of seasonal respiratory illnesses in Saudi Arabia.

The project combines historical influenza surveillance data with weather-related variables to forecast influenza positivity rates across multiple future time horizons.

By leveraging machine learning, statistical forecasting, and deep learning techniques, RespiPredict-AI aims to support data-driven public health analysis through predictive modeling and an interactive visualization dashboard.

Project Objectives

* Develop machine learning models to forecast influenza positivity rates.
* Compare different forecasting approaches and identify suitable models.
* Analyze historical seasonal patterns and trends in influenza activity.
* Evaluate forecasting performance using time-aware validation techniques.
* Provide an interactive dashboard for exploring predictions and model performance.

Dataset

The project uses weekly national influenza surveillance data obtained from the World Health Organization (WHO) FluNet.

Dataset Details

Attribute	Description
Study Period	January 2017 – July 2026
Target Variable	Influenza Positivity Rate
Additional Features	Temperature and Relative Humidity
Data Frequency	Weekly
Geographic Scope	Saudi Arabia (National Level)
Data Type	Aggregated Surveillance Data

The project focuses on national-level forecasting rather than individual patient records.

Methodology

The project follows a structured forecasting pipeline consisting of the following stages:

1. Data Collection: Obtaining historical influenza surveillance and weather data.
2. Data Preprocessing: Cleaning and preparing datasets for analysis.
3. Data Integration: Combining influenza surveillance data with weather-related variables.
4. Missing Value Handling: Addressing incomplete observations.
5. Feature Engineering: Creating relevant predictive features.
6. Model Training: Training forecasting models using time-based data splitting.
7. Model Evaluation: Comparing model performance using appropriate forecasting metrics.
8. Forecast Generation: Producing predictions for different future horizons.
9. Dashboard Visualization: Presenting forecasts, historical trends, and model comparisons through an interactive dashboard.

Machine Learning and Forecasting Models

The project investigates and compares multiple machine learning, statistical, and deep learning approaches.

Category	Models
Machine Learning	Random Forest, LightGBM
Linear Models	Ridge Regression, ElasticNet
Gradient Boosting	HistGradientBoosting
Deep Learning	Long Short-Term Memory (LSTM)
Statistical Forecasting	ARIMA, SARIMAX
Ensemble Learning	Ensemble Models
Baseline Models	Naive Forecasting Baselines

Forecasting Horizons

The system evaluates influenza positivity rate predictions across three future time horizons:

Forecast Horizon	Description
1 Week Ahead	Predicting the following week
2 Weeks Ahead	Predicting two weeks ahead
4 Weeks Ahead	Predicting four weeks ahead

Model Evaluation

Model performance is assessed using the following metrics and validation approaches:

Evaluation Metrics

* Mean Absolute Error (MAE): Measures the average absolute difference between actual and predicted values.
* Root Mean Squared Error (RMSE): Measures prediction errors while assigning greater weight to larger errors.
* Forecast Skill: Evaluates forecasting performance relative to the persistence baseline.

Validation Strategies

* Time-Based Validation.
* Rolling-Origin Evaluation.

Model selection is performed using validation data, while the test period is reserved for final performance evaluation.

Best Selected Models

Based on the project’s model selection process, the following models were selected for each forecasting horizon:

Forecast Horizon	Selected Model
1 Week Ahead	Random Forest
2 Weeks Ahead	Ensemble Model
4 Weeks Ahead	SARIMAX

Interactive Dashboard

RespiPredict-AI includes an interactive dashboard developed using Streamlit.

The dashboard provides a user-friendly interface for exploring influenza forecasts, historical trends, and model performance across different prediction horizons.

Dashboard Features

* Dashboard Overview: Provides an overview of the forecasting system and its results.
* Forecast Visualization: Displays predicted influenza positivity rates across different forecasting horizons.
* Model Performance Comparison: Enables exploration and comparison of forecasting model performance.


## Dashboard Screenshots
## Dashboard Screenshots

### Dashboard Overview
![Dashboard Overview](docs/images/Dashboard Overview .jpg)

### Forecast Visualization
![Forecast Visualization](docs/images/Forecast Visualization .jpg)

### Model Performance Comparison
![Model Performance Comparison](docs/images/Model Performance Comparison .jpg)
Technologies and Libraries

The project was developed using Python and the following technologies:

Technology	Purpose
Python	Primary Programming Language
Pandas	Data Processing and Manipulation
NumPy	Numerical Computing
Scikit-learn	Machine Learning and Model Evaluation
LightGBM	Gradient Boosting
Statsmodels	Statistical Forecasting
PyTorch	Deep Learning
Streamlit	Interactive Dashboard Development
Matplotlib	Data Visualization
Plotly	Interactive Data Visualization

Project Scope and Limitations

RespiPredict-AI is an academic research prototype developed to forecast and analyze seasonal influenza trends in Saudi Arabia.

The project focuses on aggregated national-level influenza surveillance data and weather-related variables.

Its primary purpose is to support forecasting research and data-driven public health analysis.

Important: The system is not intended to replace official public health surveillance systems, clinical diagnosis, or professional medical decision-making.

Future Work

Potential future improvements include:

* Improving forecasting performance by incorporating additional data sources.
* Expanding the analysis to include other seasonal respiratory illnesses.
* Enhancing dashboard functionality and visualization capabilities.
* Exploring additional forecasting algorithms and ensemble techniques.
* Integrating more environmental and epidemiological variables.
* Investigating additional approaches to improve prediction accuracy and reliability.

Repository

GitHub Repository:
RespiPredict-AI

⸻

Graduation Project

Developed as an academic Graduation Project, demonstrating the application of Artificial Intelligence, Machine Learning, and Time Series Forecasting in public health research.
