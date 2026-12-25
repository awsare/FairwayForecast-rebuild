"""Train the tuned gradient boosting model and register it as staging.

Fits on all labelled rows of train_cleaned_features.csv using the best params from
configs/, logs the model to MLflow and registers it as a new version of
course-demand with the 'staging' alias. The run also logs the RMSE of the latest
'Gradient boosting (best)' walk-forward backtest, which promote.py judges the version
by, so run backtest.py first.

Usage: python scripts/register.py
"""
import mlflow
import pandas as pd
from mlflow import MlflowClient
from sklearn.ensemble import HistGradientBoostingRegressor

from fairwayforecast.models import TARGET, get_feature_columns, load_params
from fairwayforecast.paths import PROCESSED, ROOT

NAME = 'course-demand'
mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
client = MlflowClient()

# score to judge it by: the latest gradient boosting backtest
backtest = mlflow.search_runs(
    experiment_names=['walk-forward'],
    filter_string="run_name = 'Gradient boosting (best)'",
    order_by=['start_time DESC'], max_results=1)

df = pd.read_csv(PROCESSED / 'train_cleaned_features.csv').dropna(subset=[TARGET])
model = HistGradientBoostingRegressor(random_state=42, **load_params('best')['Gradient boosting'])
model.fit(df[get_feature_columns(df)], df[TARGET])

mlflow.set_experiment('registry')
with mlflow.start_run():
    mlflow.log_metric('backtest_rmse', backtest.iloc[0]['metrics.rmse'])
    info = mlflow.sklearn.log_model(model, name='model', registered_model_name=NAME,
                                    serialization_format='cloudpickle')

client.set_registered_model_alias(NAME, 'staging', info.registered_model_version)
print('staging -> version', info.registered_model_version)