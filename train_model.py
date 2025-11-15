from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import joblib


def normalize_skills(text: str | List[str]) -> List[str]:
    if isinstance(text, list):
        raw = text
    else:
        # split on commas and semicolons
        raw = [t for part in str(text).split(';') for t in part.split(',')]
    return sorted({t.strip().lower() for t in raw if t and t.strip()})


def features_for_pair(user_skills: List[str], job_skills: List[str]) -> Tuple[int, float, int, int]:
    user_set = set(user_skills)
    job_set = set(job_skills)
    overlap = len(user_set & job_set)
    union = len(user_set | job_set) or 1
    jaccard = overlap / union
    return overlap, jaccard, len(user_set), len(job_set)


def main():
    project_root = Path(__file__).resolve().parent
    # Try multiple common filenames
    candidates = [
        project_root / 'Job Datsset.csv',
        project_root / 'Job Dataset.csv',
        project_root / 'job_dataset.csv',
    ]
    csv_path = next((p for p in candidates if p.exists()), None)
    if not csv_path:
        raise FileNotFoundError('Could not find Job Datsset.csv (or Job Dataset.csv) in project root')

    df = pd.read_csv(csv_path)

    # Expect columns: User_Skills, Job_Requirements, Match_Score
    required_cols = ['User_Skills', 'Job_Requirements', 'Match_Score']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f'Missing required column in CSV: {col}')

    # Drop rows with missing values in these columns
    df = df.dropna(subset=required_cols).copy()

    # Build features
    feats = []
    for _, row in df.iterrows():
        user_sk = normalize_skills(row['User_Skills'])
        job_sk = normalize_skills(row['Job_Requirements'])
        overlap, jaccard, user_cnt, job_cnt = features_for_pair(user_sk, job_sk)
        feats.append((overlap, jaccard, user_cnt, job_cnt))

    X = np.array(feats, dtype=float)
    y = df['Match_Score'].astype(float).values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mse = mean_squared_error(y_test, preds)
    print(f'MSE: {mse:.4f}')

    out_path = project_root / 'random_forest_model.pkl'
    joblib.dump(model, out_path)
    print(f'Saved model to {out_path}')


if __name__ == '__main__':
    main()


