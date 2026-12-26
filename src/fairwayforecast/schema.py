"""Schema checks for the raw files and the cleaned training data."""
import pandas as pd

from fairwayforecast.features import OUTLOOKS

COLUMNS = ['Date', 'Weekday', 'Month', 'Season', 'Holiday', 'Event', 'Temperature', 'Humidity', 'Windy', 'Outlook',
           'Fcst_Temperature', 'Fcst_Humidity', 'Fcst_Windy', 'Fcst_Outlook', 'Crowdedness']
CLEAN_COLUMNS = [c for c in COLUMNS if c != 'Season']
MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
CALENDAR_COLS = ['Date', 'Weekday', 'Month', 'Holiday']  # never blank

# Raw ranges are wide enough for the known unit errors: Fahrenheit temperatures and percentage Crowdedness
RAW_RANGES = {'Temperature': (-40, 130), 'Fcst_Temperature': (-40, 50), 'Humidity': (0, 100),
              'Fcst_Humidity': (0, 100), 'Crowdedness': (0, 100)}
CLEAN_RANGES = {**RAW_RANGES, 'Temperature': (-40, 50), 'Crowdedness': (0, 1)}


class SchemaError(ValueError):
    """A frame doesn't match the expected schema. The message lists every problem found."""


def _check(df, columns, months, ranges):
    missing = [c for c in columns if c not in df.columns]
    extra = [c for c in df.columns if c not in columns]  # an unexpected column would silently become a feature
    if missing or extra:
        raise SchemaError(f'columns: missing {missing}, unexpected {extra}')

    problems = [f'{c}: has blank values' for c in CALENDAR_COLS if df[c].isna().any()]

    allowed = {'Weekday': range(7), 'Month': months, 'Holiday': [0, 1], 'Windy': [0, 1], 'Fcst_Windy': [0, 1],
               'Outlook': OUTLOOKS, 'Fcst_Outlook': OUTLOOKS}
    for c, values in allowed.items():
        bad = df[c].dropna()
        bad = bad[~bad.isin(values)]
        if len(bad):
            problems.append(f'{c}: unexpected values {bad.unique().tolist()[:5]}')

    for c, (low, high) in ranges.items():
        if not pd.api.types.is_numeric_dtype(df[c]):
            problems.append(f'{c}: not numeric')
        elif not df[c].dropna().between(low, high).all():
            problems.append(f'{c}: values outside [{low}, {high}]')

    return problems


def _raise_if(problems):
    if problems:
        raise SchemaError('; '.join(problems))


def validate_raw(df):
    """Check a frame as read from a raw csv. Returns it unchanged, or raises SchemaError."""
    problems = _check(df, COLUMNS, MONTHS, RAW_RANGES)
    if pd.to_datetime(df['Date'], format='%Y-%m-%d', errors='coerce').isna().any():
        problems.append('Date: not all YYYY-MM-DD')
    _raise_if(problems)
    return df


def validate_clean(df):
    """Check a cleaned training frame, one row per day. Returns it unchanged, or raises SchemaError."""
    problems = _check(df, CLEAN_COLUMNS, range(1, 13), CLEAN_RANGES)
    if not pd.api.types.is_datetime64_any_dtype(df['Date']):
        problems.append('Date: not a datetime')
    elif not df['Date'].diff().iloc[1:].eq(pd.Timedelta(days=1)).all():
        problems.append('Date: not consecutive days')
    if not df['Event'].isin([0, 1]).all():
        problems.append('Event: not all 0 or 1')
    _raise_if(problems)
    return df
