"""Tests for build_features: feature values, and no dependence on same-day or future values."""
import numpy as np
import pandas as pd
import pytest

from fairwayforecast.features import build_features

SAME_DAY_COLS = ['Temperature', 'Humidity', 'Windy', 'Outlook', 'Crowdedness']  # unknown until the day is over
OFFSET = 100  # the replacement value comes from this many rows later
DAYS_PER_COL = 10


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


def test_lags_and_rolling_means(make_clean):
    df = make_clean('2021-06-01', 40)
    df['Crowdedness'] = np.arange(40) / 100  # row i is i/100, so the expected values are easy to read
    out = build_features(df)

    for lag in [1, 2, 7, 14]:
        assert out.loc[30, f'lag_{lag}'] == pytest.approx((30 - lag) / 100)
    assert out.loc[30, 'rolling_7'] == pytest.approx(np.mean(range(23, 30)) / 100)
    assert out.loc[30, 'rolling_28'] == pytest.approx(np.mean(range(2, 30)) / 100)


def test_day_off_features(make_clean):
    # Mon 2021-06-07 to Sun 2021-06-20, with holidays on Tue 8th and Mon 14th
    df = make_clean('2021-06-07', 14)
    df.loc[df['Date'].isin(pd.to_datetime(['2021-06-08', '2021-06-14'])), 'Holiday'] = 1
    out = build_features(df).set_index('Date')

    def days(col):
        return [d.day for d in out.index[out[col].astype(bool)]]

    assert days('is_weekend') == [12, 13, 19, 20]
    assert days('holiday_eve') == [7, 13]
    assert days('long_weekend') == [12, 13, 14]


def test_bridge_day(make_clean):
    df = make_clean('2021-06-07', 7)
    df.loc[df['Date'] == '2021-06-10', 'Holiday'] = 1  # Thursday, so Friday sits between two days off
    out = build_features(df)
    assert out.loc[out['bridge_day'].astype(bool), 'Date'].dt.day.tolist() == [11]


def test_golden_week_bounds(make_clean):
    out = build_features(make_clean('2021-04-27', 12))
    golden = out.loc[out['golden_week'], 'Date']
    assert (golden.min(), golden.max()) == (pd.Timestamp('2021-04-29'), pd.Timestamp('2021-05-05'))


def test_same_columns_when_an_outlook_is_absent(make_clean):
    all_sunny = make_clean('2021-06-01', 20)
    mixed = all_sunny.assign(Fcst_Outlook=['sunny', 'overcast', 'rainy', 'snow'] * 5)
    assert list(build_features(all_sunny).columns) == list(build_features(mixed).columns)
