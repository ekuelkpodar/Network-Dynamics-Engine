"""Apply the SEISMIC estimator of the package (PM-144) to the data set its
authors published, and print the error of the predicted final retweet counts.

Not a test: the data are 300 MB and are not part of the repository.  Fetch

    http://snap.stanford.edu/seismic/index.csv
    http://snap.stanford.edu/seismic/data.csv

into a directory and run ``python scripts/seismic_twitter_check.py DIRECTORY``.

What is computed, following Zhao et al., KDD 2015 (arXiv:1506.02594), Sec. 5:
the test set is the tweets posted on days 8 to 15; the final count is the
number of retweets within 14 days; a prediction is made at time t for the
tweets with at least 50 retweets by then, with the estimate of Eqs. 5-6, the
predictor of Eq. 8, the values of alpha of Table 2 and gamma n* = 20.  The
source reports the 50th, 75th and 95th percentiles of the absolute percentage
error as below 25%, 44% and 71% after 10 minutes and 15%, 30% and 62% after
one hour.  The result of the run of 2026-12-12 is in REGISTRY_ISSUES 14.C.4.
"""

from __future__ import annotations

import math
import sys

import numpy as np
import pandas as pd

from unde import analytic

S0, THETA = 300.0, 0.242
ALPHA = {5: 0.389, 10: 0.803, 15: 0.772, 20: 0.709, 30: 0.680, 60: 0.562, 120: 0.454, 180: 0.378,
         240: 0.352, 360: 0.326}
FORTNIGHT = 14 * 86400.0


def main(directory: str) -> None:
    index = pd.read_csv(f"{directory}/index.csv")
    data = pd.read_csv(f"{directory}/data.csv", dtype=np.float64)
    when = data["relative_time_second"].to_numpy()
    followers = data["number_of_followers"].to_numpy()
    train = index[index.post_time_day < 7]
    test = index[(index.post_time_day >= 7) & (index.post_time_day < 15)]
    print(f"tweets: {len(index)} (training {len(train)}, test {len(test)})")
    final_train = np.array([np.count_nonzero(when[s:e] <= FORTNIGHT)
                            for s, e in zip(train.start_ind, train.end_ind, strict=True)], np.float64)
    print(f"training set, retweets within 14 days: mean {final_train.mean():.1f}, "
          f"median {np.median(final_train):.0f} (source: 209.8 and 110)")

    errors: dict[int, list[float]] = {minutes: [] for minutes in ALPHA}
    for s, e in zip(test.start_ind, test.end_ind, strict=True):
        t, n = when[s - 1:e], followers[s - 1:e]
        order = np.argsort(t, kind="stable")
        t, n = t[order], n[order]
        t, n = t[t <= FORTNIGHT], n[: np.count_nonzero(t <= FORTNIGHT)]
        final = t.size - 1
        for minutes, alpha in ALPHA.items():
            at = 60.0 * minutes
            if np.count_nonzero(t <= at) - 1 < 50:
                continue
            # gamma n* = 20: pass the product as the mean degree with gamma = 1
            predicted = analytic.seismic_final_size(t, n, at, 20.0, S0, THETA, alpha=alpha, gamma=1.0)
            errors[minutes].append(math.inf if math.isinf(predicted) else abs(predicted - final) / final)
    print("absolute percentage error of the predicted final count")
    for minutes, values in errors.items():
        ape = np.asarray(values)
        p50, p75, p95 = np.percentile(ape, [50, 75, 95])
        print(f"  after {minutes:3d} min: {ape.size:6d} tweets, 50th {p50:.3f}, 75th {p75:.3f}, "
              f"95th {p95:.3f}, no finite prediction {np.mean(np.isinf(ape)):.4f}")


if __name__ == "__main__":
    main(sys.argv[1])
