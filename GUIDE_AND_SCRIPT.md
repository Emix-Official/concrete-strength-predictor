# Concrete Compressive Strength Predictor — How It Works, Usage Guide & Presentation Script

---

## Part 1: How to Use the Application

### 1.1 Starting the App Locally
Make sure your virtual environment is active, then launch Streamlit from the project root:

```bash
source .venv/bin/activate
streamlit run app/app.py
```

The app opens in your browser at `http://localhost:8501`.

### 1.2 Making a Prediction
1. **Pick a Preset or Enter Custom Values:**
   - Use the **Quick Mix Presets** at the top (*Standard Structural C25/30*, *High-Strength Bridge C50+*, *Eco Low-Carbon Fly Ash*, or *Early-Age 7-Day Slab*) to populate realistic values immediately, or type your own mix quantities in `kg/m³` and curing age in `days`.
2. **Click "Predict Compressive Strength":**
   - The app validates that `Cement > 0` (required to compute the Water/Cement ratio).
   - It automatically computes the two engineered features (`WaterCementRatio = Water / Cement` and `TotalBinder = Cement + Slag + FlyAsh`) and feeds all 10 features into the saved scikit-learn pipeline (`models/best_model.joblib`).
3. **Read the Outputs:**
   - **Predicted Compressive Strength (MPa):** The primary strength estimate and concrete grade pill (*Low*, *Normal Structural*, or *High-Strength*).
   - **KPI Cards:** Live `W/C Ratio`, `Total Binder (kg/m³)`, and total `Mix Density (kg/m³)`.
   - **Strength Gain Curve:** Automatically simulates how that exact mix gains strength from **1 day to 180 days** so you can compare early-age vs. 28-day vs. long-term curing.

### 1.3 Re-running the Notebooks (Optional)
All 7 notebooks in `notebooks/` are ordered sequentially (`01` through `07`). If you want to inspect plots or re-train the model:
```bash
source .venv/bin/activate
jupyter notebook
```
Run `01` → `07` in order. Notebook `07_evaluation_optimization.ipynb` exports `models/best_model.joblib`, which `app/app.py` loads automatically.

---

## Part 2: How It Works Under the Hood

1. **Data Acquisition & Cleaning (`01` & `02`):**
   - Loads `concrete_data_cleaned.xlsx` (1,005 concrete mix records, 0 nulls, 0 duplicates).
   - Standardizes column names to `Cement`, `Slag`, `FlyAsh`, `Water`, `Superplasticizer`, `CoarseAggregate`, `FineAggregate`, `Age`, and target `Strength` (MPa).
2. **Exploratory Data Analysis (`03`):**
   - Confirms **Abrams' Law** (higher Water/Cement ratio lowers strength), **Cement** as the strongest positive linear driver, and **Age** as a non-linear logarithmic-like driver of strength gain.
3. **Feature Engineering & Split (`04`):**
   - Adds `WaterCementRatio` and `TotalBinder` (total cementitious material).
   - Splits 80/20 (`random_state=42`) into `data/train.csv` (804 rows) and `data/test.csv` (201 rows).
4. **Baseline vs. Ensemble Modeling (`05`, `06`, `07`):**
   - Linear models (`LinearRegression`, `Ridge`, `Lasso`) plateau around **R² = 0.58** because concrete hydration and curing relationships are strongly non-linear.
   - Tree and ensemble models jump dramatically: `Decision Tree` (**0.8702**), `Random Forest` (**0.9197**), and `Gradient Boosting` (**0.9424**).
   - `GridSearchCV` (5-fold CV) tunes `GradientBoostingRegressor` (`n_estimators=300`, `learning_rate=0.1`, `max_depth=5`), reaching **R² = 0.9450**, **RMSE = 4.0519 MPa**, and **MAE = 2.5032 MPa** on the held-out test set.
5. **Production Pipeline (`models/best_model.joblib`):**
   - Saved as a single `sklearn.pipeline.Pipeline` (`StandardScaler` + tuned `GradientBoostingRegressor`), so the Streamlit app passes raw unscaled mix values without any training/serving skew.

---

## Part 3: Presentation / Demo Script (Spoken Walkthrough)

> **Slide 1 — Introduction & Problem Statement**  
> "Good morning/afternoon. Our project is the **Concrete Compressive Strength Predictor**. In civil engineering, testing concrete strength requires casting cylinders and waiting 28 days for a destructive crush test. If a mix fails at day 28, it causes costly delays. Our goal was to build a machine learning system that predicts compressive strength in Megapascals (MPa) instantly from mix ingredients and curing age."

> **Slide 2 — Dataset & Cleaning**  
> "We used the UCI Concrete Compressive Strength dataset—1,005 valid concrete mixes with 8 input features: Cement, Blast Furnace Slag, Fly Ash, Water, Superplasticizer, Coarse Aggregate, Fine Aggregate, and Curing Age. After standardizing the schema and verifying zero missing values or duplicates, we kept domain outliers because they represent legitimate high-strength or specialty mixes."

> **Slide 3 — EDA & Feature Engineering**  
> "During Exploratory Data Analysis, we confirmed two core civil engineering principles: first, **Abrams' Law**—as the Water-to-Cement ratio increases, strength drops sharply; second, **curing age** drives rapid early strength gain that tapers off after 28 to 56 days. Based on this, we engineered two domain features: `WaterCementRatio` and `TotalBinder`, then split the data 80/20 for training and testing."

> **Slide 4 — Model Progression & Results**  
> "We started with linear baselines—Linear Regression, Ridge, and Lasso—which all scored around **R² = 0.58**, proving the problem is highly non-linear. Moving to tree ensembles, Random Forest reached **0.9197**, and after 5-fold cross-validated GridSearch tuning, our **Gradient Boosting Regressor** achieved **R² = 0.9450** with an **MAE of 2.50 MPa** on unseen test data."

> **Slide 5 — Live App Demo**  
> "Finally, we packaged the entire `StandardScaler` and tuned model into a single scikit-learn pipeline and deployed it in a Streamlit web app. As you can see here, an engineer can select a mix preset or enter custom quantities, immediately see the predicted MPa, Water/Cement ratio, and total binder, and inspect the **1-to-180-day Strength Gain Curve** for that exact mix before pouring a single batch. Thank you."
