# Titanic Survival Prediction

A complete ML project predicting Titanic passenger survival using Logistic Regression and Random Forest.

## Project Structure
```
Titanic_Survival_Prediction/
├── Titanic-Dataset.csv       # Raw dataset
├── Titanic_Project.ipynb     # Full ML notebook (EDA + Training + Evaluation)
├── app.py                    # Streamlit web app
├── model.pkl                 # Trained Random Forest model
├── requirements.txt          # Dependencies
└── README.md                 # This file
```

## Setup
```bash
pip install -r requirements.txt
```

## Run Notebook
Open `Titanic_Project.ipynb` in Jupyter Notebook.

## Run Streamlit App
```bash
streamlit run app.py
```

## Results
| Model | Accuracy |
|---|---|
| Logistic Regression | 81.01% |
| Random Forest | 81.01% |

## Key Findings
- **Females** had significantly higher survival rates than males
- **1st class** passengers survived more than 2nd and 3rd class
- Top features: **Sex, Fare, Age, Pclass**

## Tech Stack
- Python, Pandas, NumPy
- Scikit-learn (ML Models)
- Matplotlib, Seaborn (Visualization)
- Streamlit (Deployment)
- Joblib (Model Saving)
