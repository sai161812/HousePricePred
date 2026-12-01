# House price regression experiment

A local training script comparing linear regression and a random forest on the checked-in housing CSV. The repository contains the training script, dataset, dependency list, and a serialized linear-regression model.

## Run

Create and activate a Python virtual environment, then run from this repository's root:

```sh
python -m pip install -r requirements.txt
python main.py
```

The script reads `houseprice.csv` from the current directory, maps yes/no features, one-hot encodes furnishing status, and makes an 80/20 train/test split with seed 42. It prints MAE, MSE/RMSE, R², coefficients, and random-forest feature importance. Matplotlib opens an actual-versus-predicted plot and a residual plot; close each window to let the script continue.

The final step writes `houseprice_model.pkl`, overwriting an existing file with that name. It saves the linear-regression estimator, not the random forest or an input-preprocessing pipeline. Record the encoded feature names and their order if you build an inference path; raw rows cannot be passed straight into this estimator.

### Run without a desktop display

Use Matplotlib's `Agg` backend when running on a remote shell or in CI. The script prints the evaluation metrics and writes the model without opening plot windows. It does not save plot images.

```sh
MPLBACKEND=Agg python main.py
```

In PowerShell, set `$env:MPLBACKEND = 'Agg'` before running `python main.py`. Run `Remove-Item Env:MPLBACKEND` afterward to restore normal plot windows in that shell.

## Scope and limitations

This is a single-split learning experiment, not a deployed prediction API or a validated property valuation product. The dataset's source, licensing, geographic coverage, and price units are not documented here, so the results should not be generalized to a local housing market. Evaluation uses only that one held-out split; there is no external validation, cross-validation, or automated test suite.

Only deserialize trusted model files. Pickle-based formats can execute code, and compatibility with a different scikit-learn version is not established. Prefer rerunning the inspected training script in your own environment over assuming the checked-in artifact matches it.
