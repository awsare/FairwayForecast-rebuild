"""Leakage test for build_features: nothing may depend on same-day or future values."""
import numpy as np
import pandas as pd
import pytest

from fairwayforecast.clean import clean
from fairwayforecast.features import build_features
from fairwayforecast.paths import RAW

SAME_DAY_COLS = ['Temperature', 'Humidity', 'Windy', 'Outlook', 'Crowdedness']  # unknown until the day is over
OFFSET = 100  # the replacement value comes from this many rows later
DAYS_PER_COL = 10


@pytest.fixture(scope='module')
def cleaned():
    """The cleaned training data, built from the raw file so no notebook has to run first."""
    return clean(pd.read_csv(RAW / 'golf_demand_expanded_train.csv'))


@pytest.fixture(scope='module')
def base(cleaned):
    return build_features(cleaned)


def changed(a, b):
    """True where a cell differs between two feature sets; the target column itself is ignored."""
    return ((a != b) & ~(a.isna() & b.isna())).drop(columns='Crowdedness')


@pytest.mark.parametrize('col', SAME_DAY_COLS)
def test_no_leakage(cleaned, base, col):
    """Change one day's value, rebuild, and check no feature moved on that day or earlier."""
    rng = np.random.default_rng(42)
    leaks = []
    for k in rng.choice(len(cleaned) - OFFSET, DAYS_PER_COL, replace=False):
        alt = cleaned.copy()
        alt.loc[k, col] = cleaned.loc[k + OFFSET, col]
        moved = changed(build_features(alt), base).iloc[:k + 1].any()
        leaks += [(str(cleaned.loc[k, 'Date'].date()), f) for f in moved[moved].index]

    assert not leaks, f'features that reacted to {col} (day altered, feature): {leaks}'
