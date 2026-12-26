"""Fixtures shared by the test files."""
import pandas as pd
import pytest

from fairwayforecast.clean import clean
from fairwayforecast.paths import RAW


@pytest.fixture(scope='session')
def cleaned():
    """The cleaned training data, built from the raw file so no notebook has to run first."""
    return clean(pd.read_csv(RAW / 'golf_demand_expanded_train.csv'))


@pytest.fixture
def make_clean():
    """Factory for a small, unremarkable cleaned frame: make_clean(start_date, number_of_days)."""
    def make(start, days):
        dates = pd.date_range(start, periods=days, freq='D')
        return pd.DataFrame({
            'Date': dates, 'Weekday': dates.day_of_week, 'Month': dates.month, 'Holiday': 0, 'Event': 0,
            'Temperature': 20.0, 'Humidity': 50.0, 'Windy': 0.0, 'Outlook': 'sunny',
            'Fcst_Temperature': 20.0, 'Fcst_Humidity': 50.0, 'Fcst_Windy': 0.0, 'Fcst_Outlook': 'sunny',
            'Crowdedness': 0.5,
        })
    return make
