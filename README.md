# Predicting Mass Transfer Coefficients (kL a) in Gas–Liquid Systems

## Overview
This project demonstrates a complete machine learning workflow to predict the volumetric mass transfer coefficient (kL a) in gas–liquid reactors using operating parameters. It includes synthetic data generation, preprocessing, model training, explainability, and a REST API for predictions.

## Features
- Synthetic and custom data support
- Preprocessing pipeline (scaling, encoding, polynomial features)
- Multiple ML models (Random Forest, XGBoost, MLP)
- Cross-validation and hyperparameter search
- Model explainability (Permutation Importance, SHAP)
- Sensitivity analysis
- Flask API for predictions
- Unit tests


## Usage
### Train Model
```bash
python main.py --train
```

After training, the following graphs are generated:

#### 1. Feature Importance (Random Forest)
Shows which input features are most important for predicting kLa.
![Feature Importance](feature_importance.png)

#### 2. Actual vs Predicted kLa
Shows how close the model’s predictions are to the true kLa values.
![Actual vs Predicted](actual_vs_predicted.png)

### Test Prediction
```bash
python main.py --test-predict
```

## Data Format
| Column            | Description                                 |
|-------------------|---------------------------------------------|
| rpm               | Agitation speed (rotations per minute)      |
| gas_flowrate      | Volumetric gas flow rate (L/min or m^3/s)   |
| reactor_volume    | Reactor volume (L)                          |
| temperature       | Celsius                                     |
| impeller_diameter | m                                           |
| sparger_type      | Categorical: 'ring', 'porous', 'single-hole'|
| baffle_width      | mm                                          |
| kLa               | Measured volumetric mass transfer coeff (1/s)|

## Requirements
See `requirements.txt` for dependencies.

## Project Structure
- `main.py`: Main script and CLI
- `data/`: Data files
- `models/`: Saved models
- `tests/`: Unit tests

# Made by Ankit Chatterjee
