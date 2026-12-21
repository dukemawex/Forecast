# Forecast

A multi-method time-series forecasting **benchmark**: instead of assuming your
favorite forecaster works, evaluate naive, drift, moving average, Holt, and
seasonal-naive on a rolling hold-out of your own data, and use the winner.

Pure stdlib Python; unit-tested; CI-verified; containerizable.

## Usage
```bash
python forecast.py data/sample_series.csv --horizon 4 --season 7
```

## Methods
- `naive` — last value
- `drift` — average slope projection
- `moving_average` — trailing window mean
- `holt` — double exponential smoothing (level + trend)
- `seasonal_naive` — repeat the last season (pass `--season`)

Evaluation is **rolling-origin**: each hold-out point is forecast from the
history that precedes it, then MAE/RMSE are averaged. The report shows which
method actually wins on your series.

## Tests
```bash
python -m unittest discover -v
```

## CI
GitHub Actions runs tests + a CLI smoke test on every push.

## Docker
```bash
docker build -t forecast-bench .
docker run --rm -v "$PWD/data:/data" forecast-bench /data/sample_series.csv --horizon 4
```

## License
MIT
