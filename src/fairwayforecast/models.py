"""The three models compared in notebooks/04_models.ipynb. Each takes (train, test) frames and returns predictions."""
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TARGET = 'Crowdedness'


def get_feature_columns(df):
    return [c for c in df.columns if c not in (TARGET, 'Date')]


def naive_train_and_predict(train, test):
    """Same weekday last week."""
    return test['lag_7']


def ridge_train_and_predict(train, test):
    features = get_feature_columns(train)
    pipe = Pipeline([('scaler', StandardScaler()), ('model', Ridge())])
    pipe.fit(train[features], train[TARGET])
    return pipe.predict(test[features])


def gradient_boosting_train_and_predict(train, test):
    features = get_feature_columns(train)
    model = HistGradientBoostingRegressor(random_state=42)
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


def fit_and_predict(name, train, test):
    """Fit on train, predict test, clipped to [0, 1]. Indexed by the test rows the model could use."""
    predict, _ = MODELS[name]
    test = drop_na_rows_for(name, test)
    return pd.Series(predict(drop_na_rows_for(name, train), test), index=test.index).clip(0, 1)
