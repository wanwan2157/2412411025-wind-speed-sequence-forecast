# Wind Speed Sequence Forecast

Machine learning course project for wind speed sequence forecasting.

## Contents

- `run_experiments.py`: downloads the three Hugging Face datasets, merges them, performs cleaning and feature engineering, trains baseline and deep learning models, and exports figures, metrics, and `.pth` model files.
- `generate_report.py`: generates a Word report from the exported results.
- `data/`: raw and processed datasets.
- `outputs/`: figures, metrics, trained model weights, and generated reports.

## Tasks

- Single-step prediction
- Multi-step prediction for the next 1 hour
- Multi-step prediction for the next 16 hours

## Models

- Linear Regression
- LSTM
- Transformer

## Run

```powershell
python run_experiments.py
python generate_report.py --student-id 2412411025 --student-name 成许璐 --github-url <repo-url>
```
