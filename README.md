# Heart Disease Prediction Model

A simple, interpretable machine learning project that predicts whether a patient
has heart disease based on 13 clinical measurements.

## Files
- `heart_disease_model.py` — main script: loads data, trains models, prints results, saves charts
- `heart.csv` — dataset (UCI Cleveland Heart Disease, 265 patients)
- `odds_ratios.png` — which factors raise/lower risk, and by how much
- `decision_tree.png` — visual flowchart of the decision rules
- `confusion_matrices.png` — how many predictions were right/wrong, per model
- `roc_curves.png` — overall discrimination ability of each model

## How to run
```
pip install pandas numpy scikit-learn matplotlib seaborn
python3 heart_disease_model.py
```

## What it does
Trains two interpretable models on the dataset:

1. **Logistic Regression** — gives an "odds ratio" for each factor (e.g. "having
   exercise-induced chest pain roughly doubles the odds of heart disease, holding
   other things equal"). This is the standard model doctors and epidemiologists
   use because every coefficient has a clear, defensible meaning.
2. **Decision Tree** (depth 4) — a flowchart of yes/no questions, e.g.
   "Is thal abnormal? → Is age over 57? → Is ca > 0?" This mirrors how a clinician
   might reason through risk factors step by step.

Both models hit ~85-89% test accuracy and ~0.94 ROC-AUC on this dataset — strong
performance for a 265-patient sample with only 13 features.

## Top risk factors found (logistic regression, by odds ratio)
| Rank | Feature | Meaning | Effect |
|---|---|---|---|
| 1 | `thal` | Thalassemia stress-test result (abnormal blood flow) | Strongly raises risk |
| 2 | `cp` | Chest pain type (asymptomatic chest pain is most concerning, counterintuitively) | Raises risk |
| 3 | `restecg` | Resting ECG abnormality | Raises risk |
| 4 | `ca` | Number of major vessels with visible blockage | Raises risk |
| 5 | `sex` | Male sex | Raises risk |
| - | `thalach` | Higher max heart rate achieved during exercise | Lowers risk (better cardiovascular fitness) |

## Predicting a new patient
Edit the `new_patient` dictionary near the bottom of `heart_disease_model.py` with
the patient's values, then re-run the script. It prints a probability (0-100%) and
a Yes/No prediction.

## Dataset details (column meanings)
| Column | Meaning |
|---|---|
| age | Age in years |
| sex | 1 = male, 0 = female |
| cp | Chest pain type (1-4; 4 = asymptomatic) |
| trestbps | Resting blood pressure (mm Hg) |
| chol | Serum cholesterol (mg/dl) |
| fbs | Fasting blood sugar > 120 mg/dl (1 = true) |
| restecg | Resting ECG result (0-2) |
| thalach | Max heart rate achieved during exercise |
| exang | Exercise-induced angina (1 = yes) |
| oldpeak | ST depression induced by exercise |
| slope | Slope of peak exercise ST segment (1-3) |
| ca | Number of major vessels colored by fluoroscopy (0-3) |
| thal | Thalassemia result (3=normal, 6=fixed defect, 7=reversible defect) |
| target | 1 = heart disease present, 0 = absent |

## Important caveat
This is a small, decades-old academic dataset (UCI Cleveland) meant for learning
and demonstration. **It is not validated for real clinical use** and should not
inform actual medical decisions. For production use, you'd want a much larger,
more recent, more diverse dataset and clinical validation.
