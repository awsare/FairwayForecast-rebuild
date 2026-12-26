"""Cleaning helpers shared by the train and test pipelines."""
import pandas as pd

from fairwayforecast.schema import validate_raw

MONTH_TO_INT = {m: i + 1 for i, m in enumerate(
    ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])}

MAX_GAP = 2  # longest gap (in days) that is filled instead of left blank
CLOSURE = ('2020-04-08', '2020-05-25')  # COVID closure, inclusive
SENSOR_OUTAGE = ('2018-07-10', '2018-07-18')  # actual weather is blank, inclusive

CATEGORICAL_COLS = ['Outlook', 'Fcst_Outlook', 'Windy', 'Fcst_Windy']
NUMERIC_COLS = ['Temperature', 'Humidity', 'Fcst_Temperature', 'Fcst_Humidity']


def keep_gaps(filled, original, max_gap=MAX_GAP):
    """Keep filled values only where the original gap is at most max_gap days long."""
    gap_len = original.isna().groupby(original.notna().cumsum()).transform('sum')
    return filled.where(original.notna() | (gap_len <= max_gap))


def encode_raw(df):
    """Check a raw csv frame against the schema, then encode it: drop Season, parse Date, Event to binary, Month to int. Outlook stays text until build_features."""
    df = validate_raw(df).drop(columns='Season')
    df['Date'] = pd.to_datetime(df['Date'], format='%Y-%m-%d')
    df['Event'] = df['Event'].notna().astype(int)
    df['Month'] = df['Month'].map(MONTH_TO_INT)
    return df


def fix_units(df):
    """Fix unit errors: Crowdedness above 1 was entered as a whole number, Temperature above 50 is Fahrenheit."""
    df = df.copy()
    df.loc[df['Crowdedness'] > 1.0, 'Crowdedness'] /= 100
    hot = df['Temperature'] > 50  # unreasonable for Celsius (122 F)
    df.loc[hot, 'Temperature'] = (df.loc[hot, 'Temperature'] - 32) * 5 / 9
    return df


def drop_duplicate_rows(df):
    """Drop rows that are exact copies of an earlier row."""
    return df.drop_duplicates()


def reindex_daily(df):
    """One row per calendar day, so shift(n) is always n days.

    Gap days are NaN rows, except Month and Weekday (rebuilt from Date) and Event and Holiday (set to 0)."""
    full = pd.date_range(df['Date'].min(), df['Date'].max(), freq='D')
    df = df.set_index('Date').reindex(full).rename_axis('Date').reset_index()
    df['Month'] = df['Date'].dt.month
    df['Weekday'] = df['Date'].dt.day_of_week
    df['Event'] = df['Event'].fillna(0).astype(int)
    df['Holiday'] = df['Holiday'].fillna(0).astype(int)  # assumed 0 on gap days
    return df


def mask_closure(df):
    """Set Crowdedness to NaN while the course was closed, since those zeros aren't demand."""
    df = df.copy()
    df['Crowdedness'] = df['Crowdedness'].mask(df['Date'].between(*CLOSURE))
    return df


def fill_sensor_outage(df):
    """Copy the day-ahead forecast into the blank actual weather columns during the sensor outage."""
    df = df.copy()
    outage = df['Date'].between(*SENSOR_OUTAGE)
    for c in ['Temperature', 'Humidity', 'Windy', 'Outlook']:
        df.loc[outage, c] = df.loc[outage, 'Fcst_' + c]
    return df


def fill_short_gaps(df):
    """Fill weather gaps of at most MAX_GAP days: carry discrete values forward, interpolate continuous ones."""
    df = df.copy()
    for c in CATEGORICAL_COLS:
        df[c] = keep_gaps(df[c].ffill(), df[c])
    for c in NUMERIC_COLS:
        df[c] = keep_gaps(df[c].interpolate(limit_area='inside'), df[c]).round(2)
    return df


def clean(df):
    """The full cleaning chain: raw training frame in, cleaned daily frame out."""
    df = fix_units(encode_raw(df))
    df = mask_closure(reindex_daily(drop_duplicate_rows(df)))
    return fill_short_gaps(fill_sensor_outage(df))
