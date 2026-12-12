# Vehicle CO2 Emissions Prediction System

**University:** COMSATS University Islamabad, Abbottabad Campus  
**Department:** Computer Science | **Class:** BCS 4B | **Semester:** Fall 2026  
**Subject:** Artificial Intelligence — Final Lab Examination (Instructor: Ms. Aisha)  

---

## Project Overview

This project transforms an earlier classical AI Route Optimization & Fuel Expense system into a complete, end-to-end supervised Machine Learning regression pipeline and interactive Streamlit web application. Given vehicle specifications and fuel consumption ratings, the application predicts tailpipe carbon dioxide emissions (**`CO2 Emissions(g/km)`**) and estimates trip-level carbon footprint and fuel cost.

- **Dataset:** [CO2 Emission by Vehicles (Kaggle)](https://www.kaggle.com/datasets/debajyotipodder/co2-emission-by-vehicles) (`7,385` raw rows × `12` columns; `6,282` unique records after cleaning)
- **Final Selected Model:** Tuned `RandomForestRegressor` (`max_depth=12`, `n_estimators=120`) inside a unified Scikit-learn `Pipeline` with `ColumnTransformer`
- **Performance (Independent Test Set):** `R² = 0.9974`, `RMSE = 3.016 g/km`, `MAE = 2.064 g/km` (`5-Fold CV R² = 0.9968 ± 0.0010`)
- **Public Application URL:** `[PUBLIC_APP_URL_PLACEHOLDER — Deploy via Streamlit Community Cloud or Colab + ngrok]`

---

## Project Structure

```text
YourRegNo_FinalLab/
├── YourRegNo_FinalLab.ipynb   # Complete 19-task Google Colab notebook
├── YourRegNo_FinalLab.pdf     # PDF export of executed notebook
├── app.py                     # Streamlit prediction web application
├── model.pkl                  # Saved Scikit-learn Pipeline (preprocessing + tuned RF)
├── requirements.txt           # Python dependencies
├── dataset.csv                # Kaggle CO2 Emission by Vehicles dataset
├── README.md                  # Project documentation & deployment guide
├── VIVA_PREPARATION.md        # Companion Q&A guide for oral defense
└── screenshots/
    ├── test_1.png             # Test 1: Normal compact car (195.8 g/km)
    ├── test_2.png             # Test 2: Ethanol E85 standard SUV (233.3 g/km)
    └── test_3.png             # Test 3: Extreme 16-cylinder supercar (509.5 g/km)
```

---

## How to Run Locally

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. *(Optional)* **Re-run the training notebook:** Open `YourRegNo_FinalLab.ipynb` in Google Colab or Jupyter and click **Runtime > Restart and Run All** to regenerate `model.pkl`.
3. **Launch the Streamlit web app:**
   ```bash
   streamlit run app.py
   ```
   Open `http://localhost:8501` in your browser.

---

## How to Deploy Publicly (Streamlit Community Cloud — Recommended)

1. Rename `YourRegNo_FinalLab.ipynb` and the folder using your COMSATS registration number.
2. Push `app.py`, `model.pkl`, and `requirements.txt` to a public GitHub repository.
3. Visit [https://share.streamlit.io](https://share.streamlit.io), sign in with GitHub, select your repository and `app.py`, and click **Deploy**.
4. Paste the generated public URL into Task 1 and Task 18 of `YourRegNo_FinalLab.ipynb`.
