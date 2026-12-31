# StockPredictor_RNN

A PyTorch RNN that predicts the next minute's closing price, tested against simple baselines.

**Result: the RNN does not beat repeating the last price.** On this dataset it is about equal to that baseline, so it should not be used for trading decisions.

| Method | Mean error (MAE) | RMSE | Within 5% |
|---|---|---|---|
| Average training price | 98.2 | 99.6 | 100% |
| **Repeat the last close** | **2.60** | **3.49** | **100%** |
| RNN (5 training runs) | 2.60 – 2.63 | 3.50 – 3.53 | 100% |

Errors are in price points, on the last 201 rows, which the model never saw in training. Prices are around 9,000.

## What changed from the first version

The first version reported "100% accuracy within 5%". That number was misleading: prices in this file move only 2.6% from lowest to highest, so guessing the average price every time also scores 100%.

Problems fixed:

- **No baseline.** Rerunning the first version gave an average error of 11 to 13 points, against 2.6 for repeating the last close on the same rows.
- **Data leak.** The scaler was fitted on all rows, including the validation period. It now uses training rows only.
- **Meaningless input.** Volume only counts up by 1 each row in this file, so it was removed.
- **Predicting the price itself.** The model now predicts the change from the last close.
- **One split for everything.** There are now separate training, validation and test periods, in time order. Validation decides when to stop training, and test is used only for the final scores.

## Run it

```bash
pip install -r requirements.txt
python stock_predictor.py
python -m unittest discover -s tests -t .
```

`stock_analysis.ipynb` shows the same comparison with charts and opens in Colab.

## Data and limits

`stock_data.csv` holds 1,004 one-minute rows (open, high, low, close, volume) from 2 to 4 March 2010. That is under three trading days of a single price series, so these results say nothing about other stocks or periods. Exact scores can vary slightly between PyTorch versions.

## Model

One RNN layer (32 hidden units) reads the previous 30 minutes of open, high, low and close, each measured from the close before it. A linear layer outputs the next change in close. Training uses Adam and mean squared error.
