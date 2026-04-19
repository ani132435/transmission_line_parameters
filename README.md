# Transmission Line Parameters & Voltage Sag Calculator

An interactive dashboard for electrical engineers to compute transmission line parameters and predict voltage sag under fault conditions.

## Features
- R, L, C, Z, Y, Zc computation for any line length and conductor
- ABCD parameter matrix for Short, Medium (π), and Long line models
- Fault-induced voltage sag analysis with severity classification
- ML-assisted prediction using Gradient Boosting (R² = 0.99)
- Supports AAC, AAAC, ACAR, ACSR conductors

## Run locally
pip install -r requirements.txt
streamlit run app.py
