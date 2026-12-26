"""Tests for the models and their configs."""
import numpy as np
import pytest

from fairwayforecast.features import build_features
from fairwayforecast.models import MODELS, TARGET, drop_na_rows_for, fit_and_predict, load_params


@pytest.fixture
def split(make_clean):
    """Features for 120 days of noisy demand, split into the first 90 and the last 30."""
    df = make_clean('2021-01-01', 120)
    df[TARGET] = np.random.default_rng(42).uniform(0, 1, len(df))
    features = build_features(df)
    return features.iloc[:90], features.iloc[90:]


@pytest.mark.parametrize('name', MODELS)
def test_predictions_are_clipped_and_indexed_to_usable_rows(split, name):
    train, test = split
    pred = fit_and_predict(name, train, test)
    assert len(pred) > 0
    assert pred.index.equals(drop_na_rows_for(name, test).index)
    assert pred.between(0, 1).all()


@pytest.mark.parametrize('name', ['Ridge', 'Gradient boosting'])
def test_predictions_ignore_test_target(split, name):
    train, test = split
    changed = test.assign(**{TARGET: 1 - test[TARGET]})
    np.testing.assert_allclose(fit_and_predict(name, train, test), fit_and_predict(name, train, changed))


@pytest.mark.parametrize('config', ['best', 'untuned'])
@pytest.mark.parametrize('name', ['Ridge', 'Gradient boosting'])
def test_configs_are_accepted_by_the_models(split, config, name):
    fit_and_predict(name, *split, params=load_params(config)[name])
