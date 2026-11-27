# Turbofan Engine Predictive Maintenance (NASA C-MAPSS)

Predicting how many flight cycles an aircraft engine has left before failure, and flagging engines that are close to failing, from run-to-failure sensor data. Built with the PACE framework (Plan, Analyze, Construct, Execute) in Python and scikit-learn.

**Notebook:** [`CMAPSS_PACE_Predictive_Maintenance_v3.ipynb`](CMAPSS_PACE_Predictive_Maintenance_v3.ipynb)

## Business problem

An unplanned in-service engine failure costs far more than a planned maintenance visit, but pulling an engine too early wastes useful life. A maintenance planner needs two things:

1. **Regression:** an estimate of Remaining Useful Life (RUL) for each engine.
2. **Classification:** an "inspect now" alert when an engine is within 30 cycles of failure.

## Results (FD001, 100 unseen test engines)

| Task | Approach | Result |
|---|---|---|
| RUL regression | Tuned HistGradientBoosting with long rolling-window features | RMSE 15.3 cycles (95% bootstrap CI 12.8 to 17.7), MAE 11.1, R² 0.86, NASA score 361 |
| Baseline | Ridge / Linear regression on the same features | RMSE 16.4, R² 0.84 |
| 30-cycle failure alert | Alert when predicted RUL is 31 cycles or less (cutoff chosen on training data) | Accuracy 0.96, precision 0.96, recall 0.88, F1 0.92, ROC-AUC 0.99 |
| Same alert, dedicated classifier | HistGradientBoosting classifier, threshold 0.5 | Same result: 22 of 25 at-risk engines caught, 1 false alarm |

## Key findings

- **Window length was the biggest lever.** Cross-validated RMSE fell from about 18.6 (raw sensors or 5 to 10 cycle windows) to 13.1 with 10, 30 and 50 cycle rolling means. Test RMSE fell from 18.3 to 15.3. Adding rolling standard deviations did not help.
- **Seven sensors carry no signal** (s1, s5, s6, s10, s16, s18, s19) and were dropped. The most useful were s4, s11, s15, s9, s12 and s8 (permutation importance).
- **Validation is by engine, not by row.** Consecutive cycles of one engine are nearly identical, so a random split leaks information and inflates scores. All tuning used `GroupKFold` on engine ID, and the test set was used once.
- **A simple regressor rule matched a dedicated classifier.** One model gives both the RUL estimate and the alert.
- **A recall-targeted classifier threshold did not transfer.** A threshold that gave 90% recall on training data gave 76% on the test engines, while the regressor cutoff held up (0.91 out-of-fold, 0.88 on test).
- **The model is most accurate when it matters most.** Mean absolute error is 3.2 cycles in the last 30 cycles of life, versus about 14 to 15 when more than 60 cycles remain.
- **RUL cap sensitivity:** caps of 110 to 140 gave test RMSE within about 1 cycle of each other. 125 is a sound choice.

## Does it generalise? FD001 to FD004

The same tuned settings were applied to all four C-MAPSS subsets, with operating-regime clustering (K-Means) and per-regime sensor standardisation on the multi-condition subsets.

| Subset | Conditions / faults | RMSE (raw sensors) | RMSE (selected features) | R² |
|---|---|---|---|---|
| FD001 | 1 / 1 | 18.3 | 15.3 | 0.86 |
| FD002 | 6 / 1 | 29.6 | 25.9 | 0.77 |
| FD003 | 1 / 2 | 22.1 | 14.6 | 0.88 |
| FD004 | 6 / 2 | 30.1 | 26.1 | 0.77 |

The engineered features helped every subset, but the model is clearly weaker with six operating regimes (RMSE about 26 versus about 15). It is not ready for a mixed-regime fleet without regime-aware modelling.

## Limitations

- C-MAPSS is simulated data, so degradation is cleaner than in real fleets. Real-world performance will probably be lower.
- Only 100 test engines and 25 at-risk ones, so one engine moves recall by 4 points.
- 55% of test predictions overestimate remaining life, which is the risky direction. A safety buffer is recommended when scheduling.
- Hyperparameter searches were small (6 to 15 random trials) to keep the notebook quick.
- The alert cutoff should be re-derived from real costs of missed failures and false alarms before any real use.

## Method overview

| PACE stage | What was done |
|---|---|
| Plan | Business context, stakeholders, success metrics (RMSE, MAE, R², NASA asymmetric score, precision, recall, F1, ROC-AUC) |
| Analyze | Data quality checks, sensor behaviour, piece-wise linear RUL target (cap 125), Spearman correlations, leakage analysis |
| Construct | Engine-wise rolling-window features, model comparison (Linear, Ridge, Random Forest, HistGradientBoosting), `RandomizedSearchCV` with `GroupKFold`, classifier threshold selection |
| Execute | One-time test evaluation, bootstrap confidence interval, permutation importance, FD001 to FD004 generalisation, cap sensitivity, recommendations |

## Run it

1. Download the NASA C-MAPSS Turbofan Engine Degradation Simulation data (`archive.zip` or the extracted `CMaps/` folder) and place it next to the notebook. The data is not included in this repo.
2. Install the requirements:

   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```

3. Open the notebook and run all cells. Expect roughly 10 to 30 minutes, since the random forest searches are the slow part.

## Tech stack

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, Jupyter

## Data source

NASA Prognostics Center of Excellence, C-MAPSS Turbofan Engine Degradation Simulation Data Set (Saxena and Goebel, 2008).

## Author

Boston Palanga | [GitHub](https://github.com/bpalanga) | algustopalanga@gmail.com
