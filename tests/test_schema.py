"""Tests for the schema checks, and the checks applied to the real files."""
import pandas as pd
import pytest

from fairwayforecast.clean import encode_raw
from fairwayforecast.paths import RAW
from fairwayforecast.schema import SchemaError, validate_clean, validate_raw


def read_raw(split):
    return pd.read_csv(RAW / f'golf_demand_expanded_{split}.csv')


@pytest.mark.parametrize('split', ['train', 'test'])
def test_raw_files_match_schema(split):
    validate_raw(read_raw(split))


def test_cleaned_data_matches_schema(cleaned):
    validate_clean(cleaned)


def test_test_file_has_every_day_once():
    """05_evaluate doesn't reindex the test set, so a gap or duplicate would shift its lags."""
    dates = pd.to_datetime(read_raw('test')['Date'])
    assert dates.tolist() == pd.date_range('2023-01-01', '2023-12-31').tolist()


@pytest.mark.parametrize('col, value', [
    ('Date', '01/02/2014'), ('Weekday', 7), ('Month', 'January'), ('Holiday', None), ('Humidity', 101),
    ('Temperature', 500), ('Outlook', 'fog'), ('Fcst_Outlook', 'fog'), ('Windy', 2), ('Crowdedness', -0.1),
])
def test_raw_rejects_bad_value(col, value):
    df = read_raw('test').astype({col: object})
    df.loc[0, col] = value
    with pytest.raises(SchemaError, match=col):
        validate_raw(df.infer_objects())


def test_raw_rejects_missing_and_extra_columns():
    df = read_raw('test').rename(columns={'Humidity': 'Humid'})
    with pytest.raises(SchemaError, match="missing \\['Humidity'\\], unexpected \\['Humid'\\]"):
        validate_raw(df)


def test_encode_raw_checks_the_schema():
    with pytest.raises(SchemaError):
        encode_raw(read_raw('test').drop(columns='Holiday'))


def test_clean_rejects_skipped_day(cleaned):
    with pytest.raises(SchemaError, match='consecutive'):
        validate_clean(cleaned.drop(index=5))


def test_clean_rejects_unfixed_units(cleaned):
    df = cleaned.copy()
    df.loc[0, 'Crowdedness'] = 85
    with pytest.raises(SchemaError, match='Crowdedness'):
        validate_clean(df)
