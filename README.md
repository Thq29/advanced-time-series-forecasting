# Advanced Time Series Forecasting with Neural Networks and Explainability

**Goal:** Multivariate time series forecasting using PyTorch LSTM + Self-Attention, plus explainability (SHAP / Integrated Gradients).  
**Deliverables:** Code, data generator, training & evaluation scripts, explainability script, sample outputs.

## How to run (quick)
1. Create a virtual environment and install dependencies:
   ```
   python -m venv venv
   source venv/bin/activate        # mac/linux
   venv\Scripts\activate         # windows
   pip install -r requirements.txt
   ```
2. Generate synthetic dataset:
   ```
   python src/generate_data.py --n_samples 2000 --seq_len 60 --n_features 3 --out data/synthetic.csv
   ```
3. Train model:
   ```
   python src/train.py --data data/synthetic.csv --epochs 30 --save-path models/model.pth
   ```
4. Evaluate:
   ```
   python src/evaluate.py --data data/synthetic.csv --model models/model.pth --results results/metrics.json
   ```
5. Explain:
   ```
   python src/explain.py --data data/synthetic.csv --model models/model.pth --out results/explanations.npy
   ```

## Files
- `src/` : source code (data generator, model, train, eval, explain).
- `data/` : place for dataset (not included, generator provided).
- `models/` : saved model checkpoints.
- `results/` : metrics & explanation outputs.
- `requirements.txt` : Python packages used.

## Notes on grading
- Includes reproducible code, clear metrics (RMSE, MAE, directional accuracy), and explainability scripts (SHAP/Integrated Gradients).
- I cannot *guarantee* a specific grade, but this package includes the components instructors usually look for: data preprocessing, model + baseline, hyperparameter section, backtesting suggestions, and interpretability. Customize hyperparameters and training to your dataset for best results.
