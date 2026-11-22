# Concrete Compressive Strength Predictor

Machine learning project that predicts concrete compressive strength (MPa) from mix ingredients and curing age, using the UCI Concrete Compressive Strength dataset.

## Features (inputs)
Cement, Blast Furnace Slag, Fly Ash, Water, Superplasticizer, Coarse Aggregate, Fine Aggregate, Age (days). Target: Compressive Strength (MPa).

## Repo Structure
```
concrete-strength-predictor/
├── data/           # Raw and cleaned CSV files (Members 2 & 3)
├── notebooks/      # One notebook per person, so no merge conflicts
├── models/         # Saved .joblib model files (Member 8)
├── app/            # Streamlit frontend (Member 1)
├── requirements.txt
├── CONTRIBUTING.md # Git workflow, read before pushing
└── README.md
```

## Run the App
```bash
pip install -r requirements.txt
streamlit run app/app.py
```

## Team
| S/N | Member Name | Matric No. | Role | Notebook / Files |
|---|---|---|---|---|
| 1 | Abiodun Olaoluwa Anuoluwapo | 24/0094 | Project Lead & Deployment | `app/`, repo, deployment |
| 2 | Adebayo Kehinde Abraham | 24/1866 | Data Acquisition & Sourcing | `notebooks/01_data_acquisition.ipynb`, `data/concrete_raw.csv` |
| 3 | Ajani Samuel Eyitemi | 24/0910 | Data Cleaning & Preprocessing | `notebooks/02_cleaning.ipynb`, `data/concrete_clean.csv` |
| 4 | Akintoye Abdul-Jabar Oluwatobiloba | 24/1420 | Exploratory Data Analysis (EDA) | `notebooks/03_eda.ipynb` |
| 5 | Babalola Oluwayoyinsola Nathan | 24/0485 | Feature Engineering & Scaling | `notebooks/04_feature_engineering.ipynb` |
| 6 | Igbafe Alicia-Rhema Ayomikun | 24/0960 | Baseline Modeling (Linear Models) | `notebooks/05_baseline_models.ipynb` |
| 7 | Isobara Emine-Imo Uduak | 24/0669 | Tree & Ensemble Modeling | `notebooks/06_tree_ensemble_models.ipynb` |
| 8 | Isong Oliver Clement | 24/2312 | Model Evaluation & Optimization | `notebooks/07_evaluation_optimization.ipynb`, `models/best_model.joblib` |
| 9 | Oladele Success Olawale | 24/0272 | Technical Report & Documentation | `README.md`, `report/` |
| 10 | Omorogieva Idahosa Anthony | 24/0976 | Presentation Slides & QA Testing | `slides/`, app testing |

## Results
_Member 8 / Member 9: add the model comparison table (R², RMSE, MAE) here._

| Model | R² | RMSE | MAE |
|---|---|---|---|
| Linear Regression | | | |
| Ridge | | | |
| Lasso | | | |
| Decision Tree | | | |
| Random Forest | | | |
| Gradient Boosting / XGBoost | | | |
