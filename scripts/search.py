"""Random hyperparameter search for Ridge and gradient boosting, logged to MLflow.

Scored by expanding-window CV on the training years only (2023 stays untouched).
Each trial is a child run of one parent run per model; view with `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

Writes the best params per model to configs/best_params.json, which models.fit_and_predict uses by default.

Usage: python scripts/search.py [--n-iter 30] [--n-splits 5] [--models Ridge "Gradient boosting"] [--no-write]
"""
import argparse
import json

import mlflow
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.model_selection import ParameterSampler

from fairwayforecast.evaluate import get_model_cv_scores
from fairwayforecast.paths import CONFIGS, PROCESSED, ROOT

SPACES = {
    'Ridge': {'alpha': loguniform(1e-2, 1e3)},
    'Gradient boosting': {
        'loss': ['squared_error', 'absolute_error'],  # absolute_error is robust to the rare collapse days
        'learning_rate': loguniform(1e-2, 3e-1),
        'max_iter': randint(100, 600),
        'max_leaf_nodes': randint(8, 64),
        'min_samples_leaf': randint(5, 60),
        'l2_regularization': loguniform(1e-3, 10),
    },
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-iter', type=int, default=30)
    ap.add_argument('--n-splits', type=int, default=5)
    ap.add_argument('--models', nargs='+', default=list(SPACES), choices=list(SPACES))
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--no-write', action='store_true', help='log to MLflow only, leave configs/best_params.json alone')
    args = ap.parse_args()

    df = pd.read_csv(PROCESSED / 'train_cleaned_features.csv', parse_dates=['Date'])
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    mlflow.set_experiment('hyperparameter-search')

    for name in args.models:
        trials = list(ParameterSampler(SPACES[name], args.n_iter, random_state=args.seed))
        with mlflow.start_run(run_name=name):
            mlflow.log_params({'model': name, 'n_iter': args.n_iter, 'n_splits': args.n_splits, 'seed': args.seed})
            best_rmse, best_params = float('inf'), None
            for i, params in enumerate(trials):
                params = {k: (v.item() if hasattr(v, 'item') else v) for k, v in params.items()}
                with mlflow.start_run(run_name=f'{name} #{i}', nested=True):
                    mlflow.log_params(params)
                    mae, r2, rmse = get_model_cv_scores(name, df, params, args.n_splits, verbose=False)
                    scores = {'mae': float(np.mean(mae)), 'rmse': float(np.mean(rmse)), 'r2': float(np.mean(r2))}
                    mlflow.log_metrics({f'cv_{k}': v for k, v in scores.items()})
                if scores['rmse'] < best_rmse:
                    best_rmse, best_params = scores['rmse'], params
                    best_scores = scores
            mlflow.log_params({f'best_{k}': v for k, v in best_params.items()})
            mlflow.log_metrics({f'best_cv_{k}': v for k, v in best_scores.items()})
            if not args.no_write:
                path = CONFIGS / 'best_params.json'
                config = json.loads(path.read_text()) if path.exists() else {}
                config[name] = best_params  # other models' entries are kept
                path.write_text(json.dumps(config, indent=2) + '\n')
            print(name, 'best', {k: round(v, 4) for k, v in best_scores.items()}, best_params)


if __name__ == '__main__':
    main()
