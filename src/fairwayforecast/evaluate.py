"""Expanding-window cross-validation and reporting."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit


def get_cv_scores(data, train_and_predict, n_splits=5):
    """MAE and R2 per fold; each fold trains on everything before its test block."""
    mae, r2 = [], []
    for train, test in TimeSeriesSplit(n_splits=n_splits).split(data):
        train_rows, test_rows = data.iloc[train], data.iloc[test]

        pred = pd.Series(train_and_predict(train_rows, test_rows), index=test_rows.index)
        pred = np.clip(pred, 0, 1)

        y_true = test_rows['Crowdedness']

        mae.append(mean_absolute_error(y_true, pred))
        r2.append(r2_score(y_true, pred))

        print(test_rows['Date'].min(), '->', test_rows['Date'].max())
    return mae, r2


def print_cv_scores(name, mae, r2):
    print(name, 'MAE per fold:', [round(m, 4) for m in mae])
    print(name, 'mean MAE:', round(sum(mae) / len(mae), 4))
    print(name, 'R2 per fold:', [round(m, 4) for m in r2])
    print(name, 'mean R2:', round(sum(r2) / len(r2), 4))
