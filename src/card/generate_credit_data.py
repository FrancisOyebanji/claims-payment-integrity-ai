"""Synthetic credit-card applicant + account data for underwriting risk modeling.

Generates a development sample and an OUT-OF-TIME (OOT) sample (a later booking
window with a mild population shift) so the model can be validated the way credit
risk models actually are — trained/validated in-time, then backtested out-of-time,
with a Population Stability Index (PSI) check between the two.

The default label (charge-off within 12 months) is produced by a KNOWN risk
process driven by credit-risk-authentic drivers, so validation can confirm the
model recovers them. All data is synthetic; no real applicants or bureau data.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

SEED = 34
N_DEV = 30000
N_OOT = 12000

FEATURES = ["fico_proxy", "utilization", "dti", "num_delinquencies_24m",
            "inquiries_6m", "months_on_book", "annual_income", "revolving_balance",
            "num_open_accounts", "age"]


def _sigmoid(z): return 1 / (1 + np.exp(-z))


def _sample(n, rng, shift=0.0):
    # shift nudges the population (older book, tighter credit) for the OOT window
    fico = np.clip(rng.normal(690 - 20 * shift, 55, n), 480, 850)
    util = np.clip(rng.beta(2, 4, n) + 0.05 * shift, 0, 1)
    dti = np.clip(rng.normal(0.28 + 0.03 * shift, 0.12, n), 0, 1.2)
    delinq = rng.poisson(0.5 + 0.15 * shift, n)
    inq = rng.poisson(1.2, n)
    mob = rng.integers(1, 120, n)
    income = np.clip(rng.lognormal(11.0, 0.5, n), 15000, 500000)
    revol = np.clip(util * rng.uniform(2000, 25000, n), 0, None)
    open_acct = rng.poisson(6, n).clip(1, 30)
    age = rng.integers(21, 80, n)

    # KNOWN default (charge-off) risk process
    z = (-2.4
         - 0.010 * (fico - 690)          # higher FICO -> lower risk (top driver)
         + 2.1 * util                     # high utilization -> higher risk
         + 1.3 * dti
         + 0.45 * delinq                  # delinquency history
         + 0.20 * inq
         - 0.004 * mob                    # seasoning lowers risk
         - 0.000004 * income
         + rng.normal(0, 0.4, n))
    p_default = _sigmoid(z)
    default = (rng.random(n) < p_default).astype(int)

    X = np.column_stack([fico, util, dti, delinq, inq, mob, income, revol, open_acct, age])
    return X, default


def generate(out_dir: str = "data/card") -> None:
    rng = np.random.default_rng(SEED)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)

    def write(path, X, y):
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(FEATURES + ["default"])
            for i in range(len(y)):
                w.writerow([round(float(v), 4) for v in X[i]] + [int(y[i])])

    Xd, yd = _sample(N_DEV, rng, shift=0.0)
    Xo, yo = _sample(N_OOT, rng, shift=1.0)          # out-of-time, shifted population
    write(out / "applications_dev.csv", Xd, yd)
    write(out / "applications_oot.csv", Xo, yo)
    print(f"Wrote dev sample {N_DEV:,} (default {yd.mean():.1%}) and "
          f"OOT sample {N_OOT:,} (default {yo.mean():.1%}) to {out}/")


if __name__ == "__main__":
    generate()
