# Trusted-FL for harmful algal bloom forecasting



> Loussaief, A., et al. Trustworthy Federated Learning for Uncertainty-Aware Harmful Algal Bloom Forecasting.
> *Environmental Modelling & Software* (under review).



| Part | File |
|---|---|
| Data preparation and preprocessing (daily aggregation, imputation, Min-Max scaling, 14-step windows, time split) | `prepare_seanoe.py`, `data.py` |
| LSTM forecaster with client-specific input adapters | `model.py` |
| Local, centralized and federated training with eight aggregation strategies (FedAvg, FedProx, FedAvgM, FedNova, FedAdam, FedAdagrad, FedYogi, Median) | `training.py` |
| Evaluation: RMSE, MASE, persistence, climatology, bloom-event detection (precision, recall, F1) | `evaluation.py` |
| Baseline experiments of the article | `run_experiments.py` |
| Settings used in the article | `config.py` |



## Installation

Python 3.10 or later. No GPU is needed.



## Data

All datasets are public. 

| Client | Source | File in `data/` |
|---|---|---|
| *Alexandrium minutum*, *Pseudo-nitzschia australis*, *P. fraudulenta* | SEANOE, https://doi.org/| 
| *Karenia brevis* | NOAA NCEI HABSOS, https://www.ncei.noaa.gov/archive/|
| Microcystins | NOAA NCEI, https://doi.org/|


```bash
python prepare_seanoe.py
python run_experiments.py --exp paradigms     # persistence, climatology, local, centralized, FedAvg, FedYogi
python run_experiments.py --exp aggregators   # the eight aggregation strategies
python run_experiments.py --exp inputs        # with and without past bloom values
```

Results are written to `results/`. All runs use seeds 0 to 4. One run of `paradigms` takes a few minutes on a laptop CPU.

## Citation

If you use this code, please cite the article above.

## Licence

MIT. See `LICENSE`.
