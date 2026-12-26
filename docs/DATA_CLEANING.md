# Data Cleaning

Everything here is run by [notebooks/01_clean.ipynb](../notebooks/01_clean.ipynb), using the functions in [src/fairwayforecast/clean.py](../src/fairwayforecast/clean.py).
Input: `data/raw/golf_demand_expanded_train.csv`. Output: `data/processed/train_cleaned.csv`.

## Steps

| # | Step | What it does | Why |
| --- | ------ | -------------- | ----- |
| 1 | Drop `Season` | Removes the column. | `Month` already tells you the season. |
| 2 | Parse `Date` | Text becomes a real date. | Needed for sorting, gaps, and lags. |
| 3 | `Event` to 0/1 | Any event name becomes 1, blank becomes 0. | Text to numbers. |
| 4 | Encode `Outlook`, `Fcst_Outlook` | sunny=1, overcast=2, rainy=3, snow=4. | Text to numbers. |
| 5 | Encode `Month` | Jan–Dec becomes 1–12. | Text to numbers. |
| 6 | Fix `Crowdedness` units | Values above 1.0 are divided by 100. | It should be a fraction (0–1). Some rows were typed as whole percents. |
| 7 | Fix `Temperature` units | Values above 50 are converted from °F to °C. | 50 °C (122 °F) is impossible, so those rows must be Fahrenheit. |
| 8 | Drop duplicate rows | Removes exact repeat rows. | Repeats would count the same day twice. |
| 9 | Fill in missing days | Adds a blank row for every calendar day with no row. `Month` and `Weekday` are rebuilt from `Date`. `Event` and `Holiday` are set to 0. | Lets `shift(7)` mean exactly 7 days ago. |
| 10 | Mask COVID closure | `Crowdedness` is set to blank for 2020-04-08 to 2020-05-25. | The course was closed. Those zeros are not demand, so we don't want the model to learn them. |
| 11 | Fill missing weather | See below. | Weather columns have gaps. Short ones are filled, long ones stay blank. |
| 12 | Save | Writes the cleaned CSV. | |

## Filling missing weather (step 11)

1. **Sensor outage, 2018-07-10 to 2018-07-18:** the actual weather is blank, so copy in that day's forecast (`Fcst_` columns).
2. **Any other gap of 1-2 days:**
   - `Outlook`, `Windy` (categories): carry the last value forward.
   - `Temperature`, `Humidity` (numbers): interpolate linearly between the neighbouring days.
3. **Longer gaps (the 21 missing days in 2017):** left blank, not invented.

Caveat: interpolation uses the next known day, so a filled value can see at most 2 days ahead. That is small, but it is still a look-ahead.

## Rows that stay blank on purpose

Closure days and missing days keep a blank `Crowdedness` (and, for the 21 missing days, blank weather) so the calendar stays intact. When training, rows with a blank `Crowdedness` or a blank lag feature are dropped. The lag features are built in [notebooks/03_features.ipynb](../notebooks/03_features.ipynb), and the saved CSV still contains the blank rows.
