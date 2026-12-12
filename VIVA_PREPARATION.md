# Viva Preparation Guide — BCS 4B AI Lab Final Examination

**Project:** Vehicle CO2 Emissions Prediction System  
**Student Note:** Use these concise, beginner-friendly answers to explain every step of your project confidently to Ms. Aisha.

---

### 1. Dataset and Target Variable
- **Q: What dataset did you use and what are you predicting?**
  - **A:** I used the *CO2 Emission by Vehicles* CSV dataset from Kaggle (`7,385` rows and `12` columns; `6,282` unique rows after removing duplicates). The target variable is **`CO2 Emissions(g/km)`**, which is the grams of carbon dioxide a car emits per kilometer driven.

### 2. Classification vs. Regression
- **Q: Why is this a regression problem instead of classification?**
  - **A:** Classification predicts categories (like Yes/No or Low/Medium/High), whereas regression predicts continuous numerical values. Since `CO2 Emissions(g/km)` is a continuous number ranging from `96` to `522 g/km`, this is a **supervised regression** problem.

### 3. Missing-Value Handling
- **Q: How did you handle missing values?**
  - **A:** First I checked `df.isnull().sum()` during cleaning and confirmed the dataset had zero missing values. I still included `SimpleImputer(strategy='median')` for numeric columns and `SimpleImputer(strategy='most_frequent')` for categorical columns inside the pipeline so real-world user inputs with missing values will not crash the deployed app.

### 4. Duplicate Removal
- **Q: Why did you remove duplicate rows?**
  - **A:** The dataset had `1,103` exact duplicate rows (`7,385 → 6,282`). If duplicates remained, identical cars could appear in both the training set and the test set, causing data leakage and artificially inflated test scores.

### 5. Outlier Handling
- **Q: Did you detect outliers, and why didn't you delete them?**
  - **A:** Yes, using boxplots and the IQR rule (`Q1 - 1.5*IQR` to `Q3 + 1.5*IQR`), I found outliers for high-performance supercars and large pickup trucks. I kept them because they are genuine real-world vehicles—not sensor errors—and the model needs to predict extreme vehicles accurately too.

### 6. Feature Engineering
- **Q: What new features did you create and why?**
  - **A:** I created two features after splitting the data:
    1. `City_Hwy_Fuel_Ratio` (`City / Hwy` fuel consumption), which distinguishes hybrids/efficient urban cars from heavy stop-and-go vehicles.
    2. `Displacement_Per_Cylinder` (`Engine Size / Cylinders`), which captures engine architecture differences (e.g., turbocharged 4-cylinder vs. large V8/V12).

### 7. Train/Test Split & Data Leakage
- **Q: Why do we split 80/20 before scaling or encoding?**
  - **A:** `train_test_split(..., test_size=0.20, random_state=42)` reserves 20% of unseen data for fair testing. Fitting a scaler or encoder on the whole dataset before splitting causes **data leakage** because test-set statistics (means/variances) would leak into training.

### 8. StandardScaler, OneHotEncoder, ColumnTransformer, and Pipeline
- **Q: How does your preprocessing pipeline work?**
  - **A:** `StandardScaler` centers numeric features to mean 0 and standard deviation 1. `OneHotEncoder(handle_unknown='ignore')` converts text columns (`Make`, `Vehicle Class`, `Transmission`, `Fuel Type`) into binary `0/1` columns and safely ignores unseen labels. `ColumnTransformer` applies numeric transforms to numeric columns and categorical transforms to text columns, and `Pipeline` bundles preprocessing and the ML model into one leak-free unit.

### 9. Baseline Model
- **Q: What is the DummyRegressor baseline and why use it?**
  - **A:** `DummyRegressor(strategy='mean')` ignores all input features and always predicts the training average (`~250.6 g/km`). It gives a minimum sanity check (`R² = -0.0002`, `RMSE = 59.522 g/km`) that any real ML model must beat.

### 10. All Trained Models
- **Q: Which ML models did you train and compare?**
  - **A:** Beyond the baseline, I trained:
    1. **Ridge Regression** (`R² = 0.9934`, `RMSE = 4.845 g/km`): A linear model with L2 regularization to handle correlated fuel features.
    2. **Decision Tree Regressor** (`R² = 0.9957`, `RMSE = 3.907 g/km`): A single non-linear rule-based tree.
    3. **Random Forest Regressor** (`R² = 0.9974`, `RMSE = 3.049 g/km`): A bagging ensemble averaging many decision trees to reduce variance.
    4. **Gradient Boosting Regressor** (`R² = 0.9963`, `RMSE = 3.622 g/km`): A boosting ensemble where each tree corrects the previous trees' errors.

### 11. Hyperparameter Tuning, GridSearchCV & Cross-Validation
- **Q: How did you tune your final model and validate stability?**
  - **A:** Using 5-fold `GridSearchCV` on Random Forest across `n_estimators` (`[40, 80, 120]`) and `max_depth` (`[8, 12, 16]`), the best parameters were `max_depth=12` and `n_estimators=120`, achieving a 5-fold CV `R²` of `0.9968 ± 0.0010` and reducing test `RMSE` to `3.016 g/km`. Cross-validation evaluates the model across 5 rotating validation folds so results don't depend on one lucky split.

### 12. Evaluation Metrics (Regression & Classification Awareness)
- **Q: What metrics did you use, and how do they differ from classification metrics?**
  - **A:** For regression, we used **MAE** (`2.064 g/km`, average absolute error), **MSE** (`9.096`), **RMSE** (`3.016 g/km`, root mean squared error penalizing larger errors in g/km), and **R²** (`0.9974`, 99.74% variance explained). *(In classification tasks, you instead use Accuracy, Precision, Recall, F1-score, ROC-AUC, and Confusion Matrix.)*

### 13. Overfitting & Underfitting Check
- **Q: Is your model overfitting or underfitting?**
  - **A:** It is **well-fitted**. Training `R²` is `0.9991` (`RMSE = 1.800 g/km`) and testing `R²` is `0.9974` (`RMSE = 3.016 g/km`)—a tiny `0.0016` `R²` gap. Limiting `max_depth=12` and removing duplicates kept it generalizing cleanly.

### 14. Feature Importance
- **Q: Which features mattered most?**
  - **A:** `Fuel Consumption Comb (L/100 km)` (`73.1%`), `Fuel Consumption Comb (mpg)` (`18.4%`), and `Fuel Type_E` (`5.3%`, Ethanol E85) dominated predictions, followed by city fuel consumption (`1.1%`) and engine size (`1.0%`). Physically, CO2 emissions depend directly on fuel burned and fuel carbon content.

### 15. Joblib, Streamlit & Deployed App Architecture
- **Q: How does your web app work?**
  - **A:** `joblib.dump()` saved the entire `Pipeline` (`ColumnTransformer` + tuned Random Forest) into `model.pkl` (`14.94 MB`). When a user enters vehicle details in `app.py` (built with Streamlit) and clicks **Predict CO2 Emissions**, the app validates inputs, computes the exact same two engineered features (`City_Hwy_Fuel_Ratio`, `Displacement_Per_Cylinder`), calls `loaded_model.predict()`, and renders the predicted `g/km`, emission band, Plotly gauge, and trip fuel/CO2 estimates.
