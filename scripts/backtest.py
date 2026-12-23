import mlflow
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from fairwayforecast.models import MODELS, drop_na_rows_for, fit_and_predict
from fairwayforecast.paths import PROCESSED, ROOT

df = pd.read_csv(PROCESSED / 'train_cleaned_features.csv', parse_dates=['Date'])

mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
mlflow.set_experiment('walk-forward')

months = pd.period_range('2019-01', '2022-12', freq='M')  # 2023 stays untouched

for name in MODELS:
    with mlflow.start_run(run_name=name):
        mlflow.log_params({'model': name, 'retrain': 'monthly',
                           'first_month': str(months[0]), 'last_month': str(months[-1])})
        results = []
        for i, month in enumerate(months):
            train = df[df['Date'] < month.start_time]
            test = df[df['Date'].dt.to_period('M') == month].dropna(subset=['Crowdedness'])
            if drop_na_rows_for(name, test).empty:  # covid closure
                continue
            pred = fit_and_predict(name, train, test)
            actual = test.loc[pred.index, 'Crowdedness']
            mlflow.log_metric('month_rmse', root_mean_squared_error(actual, pred), step=i)
            results.append(pd.DataFrame({'actual': actual, 'pred': pred}))

        r = pd.concat(results)
        scores = {'rmse': root_mean_squared_error(r.actual, r.pred),
                  'mae': mean_absolute_error(r.actual, r.pred),
                  'r2': r2_score(r.actual, r.pred),
                  'days': len(r)}
        mlflow.log_metrics(scores)
        print(name, scores)