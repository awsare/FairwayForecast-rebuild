"""Expanding-window cross-validation and reporting."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit

from fairwayforecast.models import drop_na_rows_for, fit_and_predict


def get_cv_scores(data, train_and_predict, n_splits=5, verbose=True):
    """MAE, R2 and RMSE per fold; each fold trains on everything before its test block."""
    mae, r2, rmse = [], [], []
    for train, test in TimeSeriesSplit(n_splits=n_splits).split(data):
        train_rows, test_rows = data.iloc[train], data.iloc[test]

        pred = pd.Series(train_and_predict(train_rows, test_rows), index=test_rows.index)
        pred = np.clip(pred, 0, 1)

        y_true = test_rows['Crowdedness']

        mae.append(mean_absolute_error(y_true, pred))
        r2.append(r2_score(y_true, pred))
        rmse.append(root_mean_squared_error(y_true, pred))

        if verbose:
            print(test_rows['Date'].min(), '->', test_rows['Date'].max())
    return mae, r2, rmse


def get_model_cv_scores(name, df, params=None, n_splits=5, verbose=True):
    """get_cv_scores for a model in models.MODELS, after dropping the rows it can't use.

    params are the model's hyperparameters; None uses the tuned ones from configs/best_params.json."""
    return get_cv_scores(drop_na_rows_for(name, df),
                         lambda train, test: fit_and_predict(name, train, test, params),
                         n_splits=n_splits, verbose=verbose)


def print_cv_scores(name, mae, r2, rmse=None):
    print(name, 'MAE per fold:', [round(m, 4) for m in mae])
    print(name, 'mean MAE:', round(sum(mae) / len(mae), 4))
    print(name, 'R2 per fold:', [round(m, 4) for m in r2])
    print(name, 'mean R2:', round(sum(r2) / len(r2), 4))
    if rmse is not None:
        print(name, 'RMSE per fold:', [round(m, 4) for m in rmse])
        print(name, 'mean RMSE:', round(sum(rmse) / len(rmse), 4))
