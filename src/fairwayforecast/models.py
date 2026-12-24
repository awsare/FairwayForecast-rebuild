"""The three models compared in notebooks/04_models.ipynb. Each takes (train, test) frames and returns predictions."""
import json

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fairwayforecast.paths import CONFIGS

TARGET = 'Crowdedness'


def load_params(config='best'):
    """Hyperparameters per model from configs/<config>_params.json ('best' = tuned by scripts/search.py, 'untuned' = library defaults)."""
    return json.loads((CONFIGS / f'{config}_params.json').read_text())


def get_feature_columns(df):
    return [c for c in df.columns if c not in (TARGET, 'Date')]


def naive_train_and_predict(train, test, **params):
    """Same weekday last week."""
    return test['lag_7']


def ridge_train_and_predict(train, test, alpha=1.0):
    features = get_feature_columns(train)
    pipe = Pipeline([('scaler', StandardScaler()), ('model', Ridge(alpha=alpha))])
    pipe.fit(train[features], train[TARGET])
    return pipe.predict(test[features])


def gradient_boosting_train_and_predict(train, test, **params):
    features = get_feature_columns(train)
    model = HistGradientBoostingRegressor(random_state=42, **params)
    model.fit(train[features], train[TARGET])
    return model.predict(test[features])


# name -> (predict function, columns that must be present; None means every column)
MODELS = {
    'Naive weekly': (naive_train_and_predict, [TARGET, 'lag_7']),
    'Ridge': (ridge_train_and_predict, None),
    'Gradient boosting': (gradient_boosting_train_and_predict, [TARGET]),  # handles NaN features natively
}


def drop_na_rows_for(name, df):
    """Rows a model can use: drop only the rows missing what it needs."""
    return df.dropna(subset=MODELS[name][1])


def fit_and_predict(name, train, test, params=None):
    """Fit on train, predict test, clipped to [0, 1]. Indexed by the test rows the model could use.

    params are the model's hyperparameters; None uses the tuned ones from configs/best_params.json."""
    if params is None:
        params = load_params('best').get(name, {})
    predict, _ = MODELS[name]
    test = drop_na_rows_for(name, test)
    return pd.Series(predict(drop_na_rows_for(name, train), test, **params), index=test.index).clip(0, 1)
