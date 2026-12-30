# Freight Rate Prediction

By Aimal Khan, AI Engineer and Researcher.

This is my submission for the Spotter Labs Machine Learning Engineer assessment. The task is to predict the posted rate for freight loads, first for 12,000 validation loads from November and December 2025, and then for one fixed lane, Lexington to Fort Wayne, across every day of December.

## What I found in the data

- The training loads run from January to October 2025, and the loads to predict run from November to December 2025. This is a forward-in-time problem, so I validated it that way too.
- Distance drives the price. The correlation between distance and posted rate is 0.91, and the typical rate is about 2.15 dollars per mile. Shorter loads cost more per mile than longer ones.
- Equipment matters. Reefer loads run highest per mile, then Flatbed, then Dry Van.
- Price per mile rises from January to a summer peak around June, then eases. Seasonality is real in this data.
- Validation contains eight pickup cities that never appear in training, including Chicago, Charlotte and San Diego. A model that memorizes city names would break on those, so I used coordinates and distance for location instead.

## Data quality issues and how I handled them

- Negative weights: 292 in training and 145 in validation, down to minus 47,500. A negative load weight is impossible, so I treated those values as missing and let the model handle missing values natively. The same rule runs on validation, so both sides get identical treatment.
- Missing values: weight and market index have gaps in both files. I kept them as missing with indicator flags rather than filling in invented numbers.
- Extreme prices: 103 training loads are priced above 10,000 dollars against a median of about 2,031, with rate per mile around 8 to 9 against a typical 2.15. I did not delete them, because deleting data I cannot explain felt wrong. Instead the model trains with an absolute-error objective, so those rows cannot drag every prediction upward.

## Training and validation approach

I split by time, not randomly. The model trains on January to August 2025 and is measured on September to October 2025, which mimics the real task of predicting November and December. A random split would leak the future into training and flatter the score.

On that September to October holdout of 9,523 loads:

- Baseline, median rate per mile from training: MAE 256.95 dollars
- My model: MAE 109.87 dollars, RMSE 635.08 dollars, MAPE 4.68 percent

RMSE stays high because the extreme outlier prices dominate squared error no matter what the model predicts. MAE and MAPE describe the typical load better here, and I report all three so nothing is hidden.

For the final predictions, the model retrains on all of January to October.

## Model reasoning

XGBoost gradient boosting, predicting rate per mile rather than the raw price, then multiplying by distance. Rate per mile is the natural unit in freight, it keeps short and long loads on the same scale, and it measured better on the holdout than predicting price directly. Features are distance, weight, equipment, market index, quote signal, pickup and delivery coordinates with their differences, and calendar features including sine and cosine of day of year for seasonality.

For the December fixed lane, market index and quote signal are not provided, so I used their training medians. That keeps the December chart honest: it shows the calendar effect alone, around 808 to 809 dollars across the month, which sits inside the historical range for that exact lane in the training data.

## How to run

Install dependencies:

    pip install -r requirements.txt

Place the assessment files in the data folder as train-test.csv, validation.csv and december_chart_inputs.csv, then run:

    python src/train_predict.py

This prints the holdout results, writes validation_predictions.csv with 12,000 rows, and fills the December predictions. Then validate with the provided scorer:

    python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv

## Files

- src/features.py: feature engineering, including the cleaning rules
- src/train_predict.py: holdout evaluation, final training, both prediction files
- validation_predictions.csv: 12,000 predicted rates
- data/december_chart_inputs.csv: December fixed-lane predictions
- scorer_results/candidate_december.png: December chart from the provided scorer
- report.pdf: short written report
