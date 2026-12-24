"""Walk-forward backtest, logged to MLflow.

Retrains each model monthly over 2019-2022 (2023 stays untouched) and scores the
pooled predictions. Runs every model with the untuned and tuned configs from
configs/, so the effect of tuning shows up side by side. Naive weekly runs once,
since it has no hyperparameters.

Usage: python scripts/backtest.py
"""
import mlflow
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from fairwayforecast.models import MODELS, drop_na_rows_for, fit_and_predict, load_params
from fairwayforecast.paths import PROCESSED, ROOT

df = pd.read_csv(PROCESSED / 'train_cleaned_features.csv', parse_dates=['Date'])

mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
mlflow.set_experiment('walk-forward')

months = pd.period_range('2019-01', '2022-12', freq='M')  # 2023 stays untouched

runs = [(name, config) for name in MODELS for config in ('untuned', 'best')
        if name != 'Naive weekly' or config == 'untuned']  # naive has no hyperparameters

for name, config in runs:
    params = load_params(config).get(name, {})
    with mlflow.start_run(run_name=f'{name} ({config})'):
        mlflow.log_params({'model': name, 'config': config, 'retrain': 'monthly',
                           **{f'hp_{k}': v for k, v in params.items()},
                           'first_month': str(months[0]), 'last_month': str(months[-1])})
        results = []
        for i, month in enumerate(months):
            train = df[df['Date'] < month.start_time]
            test = df[df['Date'].dt.to_period('M') == month].dropna(subset=['Crowdedness'])
            if drop_na_rows_for(name, test).empty:  # covid closure
                continue
            pred = fit_and_predict(name, train, test, params)
            actual = test.loc[pred.index, 'Crowdedness']
            mlflow.log_metric('month_rmse', root_mean_squared_error(actual, pred), step=i)
            results.append(pd.DataFrame({'actual': actual, 'pred': pred}))

        r = pd.concat(results)
        scores = {'rmse': root_mean_squared_error(r.actual, r.pred),
                  'mae': mean_absolute_error(r.actual, r.pred),
                  'r2': r2_score(r.actual, r.pred),
                  'days': len(r)}
        mlflow.log_metrics(scores)
        print(name, config, scores)