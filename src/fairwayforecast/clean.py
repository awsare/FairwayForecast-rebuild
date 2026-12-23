"""Cleaning helpers shared by the train and test pipelines."""
import pandas as pd

OUTLOOK_TO_INT = {'sunny': 1, 'overcast': 2, 'rainy': 3, 'snow': 4}
MONTH_TO_INT = {m: i + 1 for i, m in enumerate(
    ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])}

MAX_GAP = 2  # longest gap (in days) that is filled instead of left blank


def keep_gaps(filled, original, max_gap=MAX_GAP):
    """Keep filled values only where the original gap is at most max_gap days long."""
    gap_len = original.isna().groupby(original.notna().cumsum()).transform('sum')
    return filled.where(original.notna() | (gap_len <= max_gap))


def encode_raw(df):
    """Encode a raw csv frame: drop Season, parse Date, Event to binary, Outlook and Month to ints."""
    df = df.drop(columns='Season')
    df['Date'] = pd.to_datetime(df['Date'], format='%Y-%m-%d')
    df['Event'] = df['Event'].notna().astype(int)
    df['Outlook'] = df['Outlook'].map(OUTLOOK_TO_INT)
    df['Fcst_Outlook'] = df['Fcst_Outlook'].map(OUTLOOK_TO_INT)
    df['Month'] = df['Month'].map(MONTH_TO_INT)
    return df


def fix_units(df):
    """Fix unit errors: Crowdedness above 1 was entered as a whole number, Temperature above 50 is Fahrenheit."""
    df = df.copy()
    df.loc[df['Crowdedness'] > 1.0, 'Crowdedness'] /= 100
    hot = df['Temperature'] > 50  # unreasonable for Celsius (122 F)
    df.loc[hot, 'Temperature'] = (df.loc[hot, 'Temperature'] - 32) * 5 / 9
    return df
