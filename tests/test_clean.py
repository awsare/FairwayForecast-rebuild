"""Tests for the cleaning steps, on small hand-made frames."""
import numpy as np
import pandas as pd
import pytest

from fairwayforecast.clean import (fill_sensor_outage, fill_short_gaps, fix_units, keep_gaps, mask_closure,
                                   reindex_daily)


def test_keep_gaps_fills_only_short_gaps():
    s = pd.Series([1, np.nan, np.nan, 4, np.nan, np.nan, np.nan, 8])
    out = keep_gaps(s.interpolate(), s, max_gap=2)
    assert out.iloc[:4].tolist() == [1, 2, 3, 4]
    assert out.iloc[4:7].isna().all()  # the 3-day gap is not partly filled


def test_fix_units():
    df = pd.DataFrame({'Crowdedness': [85.0, 1.0], 'Temperature': [68.0, 50.0]})
    out = fix_units(df)
    assert out['Crowdedness'].tolist() == pytest.approx([0.85, 1.0])
    assert out['Temperature'].tolist() == pytest.approx([20.0, 50.0])
    assert df['Crowdedness'].tolist() == [85.0, 1.0]  # input untouched


def test_reindex_daily_adds_missing_days(make_clean):
    df = make_clean('2021-06-07', 3).drop(index=1)
    out = reindex_daily(df)
    gap = out.iloc[1]
    assert gap['Date'] == pd.Timestamp('2021-06-08')
    assert (gap['Weekday'], gap['Month'], gap['Event'], gap['Holiday']) == (1, 6, 0, 0)
    assert np.isnan(gap['Crowdedness'])


def test_mask_closure_includes_both_ends(make_clean):
    out = mask_closure(make_clean('2020-04-07', 50))  # 2020-04-07 to 2020-05-26
    blank = out.loc[out['Crowdedness'].isna(), 'Date']
    assert (blank.min(), blank.max(), len(blank)) == (pd.Timestamp('2020-04-08'), pd.Timestamp('2020-05-25'), 48)


def test_fill_sensor_outage_only_inside_window(make_clean):
    df = make_clean('2018-07-09', 11)  # one day either side of the outage
    df['Temperature'] = np.nan
    out = fill_sensor_outage(df)
    assert out['Temperature'].iloc[1:-1].eq(20.0).all()
    assert out['Temperature'].iloc[[0, -1]].isna().all()


def test_fill_short_gaps(make_clean):
    df = make_clean('2021-06-01', 4)
    df['Temperature'] = [10.0, np.nan, np.nan, 16.0]
    df['Outlook'] = ['rainy', None, None, 'snow']
    out = fill_short_gaps(df)
    assert out['Temperature'].tolist() == [10.0, 12.0, 14.0, 16.0]
    assert out['Outlook'].tolist() == ['rainy', 'rainy', 'rainy', 'snow']
