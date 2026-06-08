# Restaurant Rating Prediction

Predict restaurant ratings using machine learning by analyzing restaurant features, pricing, customer votes, and location data.

## Download

[![Download Project](https://img.shields.io/badge/Download-Project-blue)](https://github.com/dipayansamanta172-lgtm/Restaurant-Rating-Prediction-using-Machine-Learning/archive/refs/heads/main.zip)
[![Download Dataset](https://img.shields.io/badge/Download-Dataset-green)](https://github.com/dipayansamanta172-lgtm/Restaurant-Rating-Prediction-using-Machine-Learning/raw/main/Dataset.csv)

## Overview

This project builds a predictive model to estimate restaurant ratings based on restaurant features and operational metrics. The dataset contains 9,551 restaurants across Indian cities with 21 attributes including price range, customer votes, location coordinates, and cuisine types.

The project analyzes which factors most influence restaurant ratings and uses machine learning to predict ratings for new restaurants. By comparing Linear Regression and Decision Tree models, the analysis identifies the most accurate prediction approach and reveals the key drivers of restaurant success.

## Features

- Automated data cleaning and duplicate removal
- Exploratory data analysis with correlation analysis
- Feature engineering and selection
- Two-model comparison (Linear Regression vs Decision Tree)
- Feature importance ranking
- Performance visualization and evaluation metrics
- Comprehensive output report generation

## Technologies Used

- Python 3
- Pandas (data manipulation)
- NumPy (numerical computing)
- Scikit-Learn (machine learning)
- Matplotlib (visualization)

## Dataset

**Dataset.csv** contains 9,551 restaurant records from Indian cities.

**Target Variable:** Aggregate rating (0.0 - 4.9 scale)

**Key Features Used:**
- Price range (1-4)
- Votes (customer ratings count)
- Location (City, Longitude, Latitude)
- Average cost for two
- Cuisines offered
- Online delivery and table booking availability

## Repository Structure

```
.
├── task1.py                    # Main prediction script
├── Dataset.csv                 # Restaurant data
├── output.txt                  # Detailed analysis results
├── rating_prediction_graph.png # Prediction visualization
└── README.md
```

## How It Works

1. **Dataset Loading** - Reads 9,551 restaurant records from Dataset.csv
2. **Data Cleaning** - Identifies missing values and removes duplicates
3. **Exploratory Analysis** - Calculates rating statistics, city distributions, and feature correlations
4. **Feature Engineering** - Selects relevant features and handles categorical variables with one-hot encoding
5. **Model Training** - Trains Linear Regression and Decision Tree models on 80% of data
6. **Model Evaluation** - Compares MSE and R² scores on 20% test set
7. **Output Generation** - Creates analysis report and prediction scatter plot

## Running the Project

**Windows:**
```bash
python task1.py
```

**Linux/macOS:**
```bash
python3 task1.py
```

Output files generate automatically in the same directory.

## Installation

### Prerequisites

[![Python Download](https://img.shields.io/badge/Download-Python-blue?logo=python)](https://www.python.org/downloads/)
[![VS Code Download](https://img.shields.io/badge/Download-VS%20Code-blue?logo=visualstudiocode)](https://code.visualstudio.com/)

### Install Required Libraries

```bash
pip install pandas numpy scikit-learn matplotlib
```

Or install from requirements:
```bash
pip install -r requirements.txt
```

## Output Files

**output.txt** - Complete analysis report containing:
- Dataset overview and data quality metrics
- Rating statistics (min, max, mean, median)
- Top 10 cities by restaurant count
- Average ratings by price range
- Feature correlations with ratings
- Model performance metrics (MSE and R² scores)
- Most influential features for prediction

**rating_prediction_graph.png** - Scatter plot comparing actual vs predicted ratings on test set

## Results

- Decision Tree Regressor achieved **95.41% R² score** (test set)
- Linear Regression achieved 47.28% R² score
- **Votes** is the strongest predictor (97.96% importance)
- Price range shows 0.44 correlation with ratings
- Higher-priced restaurants average 3.82 rating vs 2.00 for budget options
- New Delhi dominates dataset with 5,473 restaurants (57% of total)

## Future Improvements

- Integrate additional restaurant data sources
- Implement cross-validation for more robust evaluation
- Explore ensemble methods combining multiple models
- Add hyperparameter tuning for Decision Tree optimization
- Build REST API for real-time rating predictions

---

**Dataset Source:** Restaurant ratings and metadata from major Indian cities  
**Author:** Dipayan Samanta  
**License:** Open source
