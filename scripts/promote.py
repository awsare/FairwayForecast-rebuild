"""Promote the staging model to production, unless it scores worse.

Compares the backtest RMSE (lower is better) of the course-demand versions aliased
'staging' and 'production'. Staging takes over the 'production' alias if it is at
least as good, or if nothing is in production yet; otherwise the script exits with
an error and production stays as it was. Run register.py first.

Usage: python scripts/promote.py
"""
import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from fairwayforecast.paths import ROOT

NAME = 'course-demand'
mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
client = MlflowClient()

def rmse(version):
    return client.get_run(version.run_id).data.metrics['backtest_rmse']

staging = client.get_model_version_by_alias(NAME, 'staging')
try:
    production = client.get_model_version_by_alias(NAME, 'production')
except MlflowException:
    production = None  # first promotion

if production and rmse(staging) > rmse(production):
    raise SystemExit(f'Not promoted: {rmse(staging):.4f} is worse than {rmse(production):.4f}')

client.set_registered_model_alias(NAME, 'production', staging.version)
print('production -> version', staging.version)