# Detector study (week 4)

The week-2 benchmarks raised three questions:
- Why does z-score never alarm on BGL (F1 0)?
- Why does Isolation Forest collapse on HDFS (F1 0.02)?
- Why is PCA's F1 so far below its oracle F1, the best F1 any threshold could reach?

This study answers them on the cached benchmark windows. It changes one default and adds one option.

## Protocol

- **Data:** the same chronological split as `logpulse benchmark`, 60% train and 40% test.
- **Choosing:** every choice was made on a validation split *inside the training period*. Models are fitted on the normal windows of its first 75% and measured on its last 25%.
- **Test metrics:** printed for transparency, never used to choose.
- **Variants compared:**
  - Burst feature: median of the previous 10 windows (current), mean (first version), or no burst.
  - Detectors: z-score, plus two z-score variants (ignore constant features, or raise the std floor to 0.5), Isolation Forest, and PCA.
  - Calibration: 5-fold out-of-fold (current), or the newest 20% of training windows (first version).
  - Threshold rules: the 0.99 / 0.995 / 0.999 quantile, the max, or median + 5 / 10 / 20 MAD (median absolute deviation) of the calibration scores.

The harness is not part of the package. It loads the windows with `evaluate.load_windows`, fits the same detector classes, and computes the same metrics.

## Results

Validation F1 is the deciding column. All rows use out-of-fold calibration.

| Dataset | Detector, features, rule | Val F1 | Test P | Test R | Test F1 | Test PR-AUC |
|---|---|---|---|---|---|---|
| HDFS | PCA, median burst, q0.99 (before) | 0.498 | 0.963 | 0.422 | 0.587 | 0.764 |
| HDFS | PCA, **no burst**, q0.99 (now) | **0.563** | 0.947 | 0.521 | 0.672 | 0.929 |
| HDFS | PCA, no burst, median + 10 MAD | 0.754 | 0.861 | 0.999 | 0.925 | 0.929 |
| BGL | PCA, q0.99 (unchanged) | 0.554 | 1.000 | 0.454 | 0.624 | 0.813 |
| BGL | PCA, median + 10 MAD | 0.784 | 0.610 | 0.871 | 0.717 | 0.813 |
| BGL | PCA, median + 5 MAD | 0.821 | 0.453 | 0.953 | 0.614 | 0.813 |
| BGL | z-score, q0.99 | 0.017 | 0 | 0 | 0 | 0.595 |
| BGL | z-score, median + 10 MAD | 0.715 | 0.315 | 0.752 | 0.444 | 0.595 |
| HDFS | z-score, q0.99 | 0.113 | 0.957 | 0.352 | 0.515 | 0.964 |
| HDFS | z-score, median + 10 MAD | 0.113 | 0.868 | 1.000 | 0.929 | 0.964 |

### 1. No burst feature for sessions (adopted)

HDFS is windowed by block id. The previous ten windows are ten unrelated blocks, so "volume against the recent median" measures nothing. Dropping the feature was better on validation (F1 0.498 → 0.563, PR-AUC 0.740 → 0.760). It also raised test PR-AUC from 0.764 to 0.929.

On BGL's time windows, burst made no measurable difference either way. It stays there, because a traffic jump is a real signal in live use.

Change: `FeatureSpace(sessions=True)` sets burst to 1 for every window. The column stays, so the feature layout is the same in every mode. This is the same reasoning as the earlier fix that stopped counting unrelated sessions as "anomalous windows in a row".

### 2. Median + k·MAD threshold (opt-in, not the default)

`median + 10·MAD` of the out-of-fold scores beat the 0.99 quantile on validation for PCA on both datasets, and matched or beat it for z-score. It is what finally makes z-score alarm on BGL (test F1 0 → 0.444).

It stays opt-in (`model.threshold_mads: 10`) because it trades precision for recall:
- BGL test precision falls from 1.00 to 0.61.
- On the small synthetic log in the test suite, false alarms on quiet windows double.

For an alerting tool, alert fatigue is the failure that gets a tool switched off. A quantile also has a meaning an operator can reason about: "about 1% of normal windows alarm". Validation picked 5 MAD on BGL and 10 on HDFS, so no single k is clearly right either. When MAD is 0 (over half the scores tie), the quantile is used, since a median rule would alarm on every window above typical.

### 3. Why z-score never alarms on BGL with q0.99

Its score is the largest |z| over hundreds of sparse template columns. Normal training windows already hit extreme values: a template that is rare in the folds a model was fitted on has a std at the floor (0.1), so any occurrence gives a huge z. The 99th percentile of out-of-fold scores therefore sits above nearly every anomaly (validation recall 0.009).

The ranking itself is reasonable (test ROC-AUC 0.856). Raising the std floor to 0.5 or ignoring constant columns made the ranking worse, not the threshold better. The MAD rule above is the fix that works.

### 4. Why Isolation Forest collapses on HDFS

It is not the random seed:

| Fitted on | ROC-AUC, seeds 0 / 1 / 2 / 42 |
|---|---|
| All normal training sessions | 0.867 / 0.866 / 0.865 / 0.867 |
| Oldest 80% of them | 0.973 / 0.990 / 0.985 / 0.986 |

HDFS's normal traffic changes during the training period:
- Two templates and *any* WARN line appear in about half of the older normal sessions (47–50%), but in none of the newest 20% and none of the normal test sessions.
- 43% of test anomalies contain a warning.

Isolation Forest builds each tree from 256 random rows, so the trees mix both regimes, and the ranking degrades. On top of that, it cannot score values beyond its training range (DECISIONS #12). With out-of-fold calibration, the threshold sits above every validation anomaly. PCA, fitted on all the data at once, handles the shift. That is one more reason PCA is the default.

## Not adopted

- **Mean instead of median burst.** On HDFS's test set, mean burst gave PCA a higher PR-AUC (0.907), but validation preferred median (0.740 vs 0.712), and now there is no burst on sessions at all.
- **The newest-20% calibration slice** (the first version) beat out-of-fold calibration in a few validation rows. It swung widely between datasets, and with MAD rules it often flagged every window (precision 0.05).
- **A tighter quantile** (0.995, 0.999). With the adopted features, it gave the same or lower validation F1 for PCA on both datasets. BGL fell from 0.554 to 0.058 at 0.995.
