# Titanic Survival Prediction

A beginner-friendly, end-to-end machine learning project using the [Kaggle Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic) dataset. I explore the data, train and evaluate decision-tree and random-forest classifiers, and test feature engineering ideas.

## Project overview

**Task:** Predict whether each Titanic passenger survived (`Survived` = 0 or 1) from tabular features.  
**Environment:** Python, Jupyter Notebook, pandas, matplotlib, scikit-learn.  
**Models:** Decision Tree, Random Forest.  
**Evaluation:** Stratified train/validation split, five-fold cross-validation, and Kaggle leaderboard submission.

## Workflow

1. Explore passenger characteristics, missing values, and survival rates by sex and passenger class.
2. Prepare numerical and categorical features with `ColumnTransformer` and `Pipeline` (`SimpleImputer`, `OneHotEncoder`).
3. Train a decision tree and visualize its structure and feature importances.
4. Compare models and tune hyperparameters with five-fold `GridSearchCV`.
5. Train a random forest and test engineered features: `FamilySize`, `IsAlone`, and `Title` (extracted from `Name`).
6. Refit the selected models on all labeled training data and generate Kaggle submission files.

## Results

The following are **recorded scores from my earlier experiments**, not scores computed from the README or guaranteed on a new split.

| Experiment | Score |
| --- | ---: |
| Random forest, 7 baseline features — Kaggle public leaderboard | **0.78229** |
| Random forest, baseline features + `Title` — Kaggle public leaderboard | 0.77751 |
| Tuned baseline random forest — five-fold CV (original tuning run) | 0.82873 |

Adding `Title` slightly improved one local cross-validation comparison but did **not** improve the Kaggle public leaderboard score. This is a useful reminder that a better validation estimate does not guarantee better performance on unseen samples.

## Getting started

1. Download `train.csv` and `test.csv` from the [competition data page](https://www.kaggle.com/competitions/titanic/data) (a Kaggle account and acceptance of competition terms may be required).
2. Create a folder named `data` inside the project, and put the files there:

   ```text
   titanic-survival-prediction/
   ├── titanic_analysis.ipynb
   ├── README.md
   ├── requirements.txt
   ├── .gitignore
   └── data/                   # Create locally; CSV files are not tracked
       ├── train.csv
       └── test.csv
   ```
3. Install dependencies in your Python environment:

   ```bash
   python -m pip install -r requirements.txt
   ```
4. Open `titanic_analysis.ipynb` in Jupyter or PyCharm and select **Restart Kernel and Run All**.
5. If desired, upload the generated `submission_v1.csv` or `submission_v2.csv` to Kaggle.

**Note:** The notebook is designed to be run from the project root (where `data/` is located), because it uses `Path("data")` to load the CSV files. Some grid searches perform many model fits.

## Key takeaways

- Deeper trees can fit the training data better while generalizing worse.
- Preprocessing inside a pipeline helps avoid leakage across cross-validation folds.
- Hyperparameters such as `max_depth` and `min_samples_leaf` should be evaluated on held-out data or cross-validation, not selected from training accuracy alone.
- More input features do not always improve generalization.
- Jupyter cells share state: a clean **Restart Kernel and Run All** is an important reproducibility check.

## Possible extensions

- Repeated cross-validation for more stable model comparison.
- Permutation feature importance.
- Further feature engineering and model calibration.

## Data attribution

Dataset and competition: [Kaggle Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic). Original Kaggle CSV files are **not included** in this repository; download them from the competition page.
