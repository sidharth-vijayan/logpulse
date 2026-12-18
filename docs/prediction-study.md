# Failure prediction study

LogPulse detects unusual activity while it is happening. This study asks a harder question: can the logs warn before a failure starts? It uses BGL, the LogHub dataset with timestamped failure labels. On BGL the answer is mostly no. A model trained to predict failures does about as well as a coin flip. It does no better than simple rules that need no training.

The numbers come from `scripts/prediction_study.py`, which writes [results/prediction.md](../results/prediction.md) and [results/prediction.json](../results/prediction.json). On the full dataset the script takes about five minutes.

## Setup

BGL's administrators tagged 348,460 of its 4.7 million lines as alerts, across 41 kinds of alert. Here a 10-minute window counts as failing if it contains one of those lines.

At the end of each window, the question is whether a failure will start within the next 1, 6 or 12 hours. It is asked in two ways. "New failure" only scores windows where nothing has failed in the past hour, so a correct answer there is a genuine warning, not a note that something is already broken. "Any window" scores every window.

The model sees LogPulse's own features for the window and for the hour before it: how often each message template appeared, plus volume, errors, warnings and never-seen templates. It is a gradient-boosted tree model (scikit-learn's `HistGradientBoostingClassifier`), with extra weight on the failure class because failures are rare.

The data is split by time:

- The model is trained on the oldest 45% of windows.
- Each scorer's alarm threshold is the one with the best F1 on the next 15%.
- Everything is tested on the last 40%. That is 85 days, with 189 new failures.

The model is compared with three simple scorers that are not trained on the labels: LogPulse's anomaly score (the PCA detector), the number of errors in the past hour, and, for "any window", whether the window is failing right now.

## Results

New failures, one hour ahead (3,574 test windows; 9.7% are followed by a failure):

| Scorer | ROC-AUC | PR-AUC | Precision | Recall | False alarms per day |
|---|---|---|---|---|---|
| Gradient boosting | 0.517 | 0.100 | 0.102 | 0.464 | 16.7 |
| LogPulse anomaly score | 0.562 | 0.114 | 0.103 | 0.977 | 34.8 |
| Errors in the last hour | 0.543 | 0.107 | 0.097 | 1.000 | 38.1 |

A ROC-AUC of 0.5 is a coin flip, and a random scorer's PR-AUC equals the base rate, 0.097. The model's warnings are right 10.2% of the time, against 9.7% for a random guess. It warns before 81 of the 189 new failures, at a cost of 17 false alarms a day. LogPulse's anomaly score ranks windows slightly better than the trained model.

With longer horizons the picture doesn't improve. Within 6 hours, 39% of quiet windows are followed by a failure; within 12 hours, 62%. When failures are that common, the threshold with the best F1 on the validation data is effectively "always warn": recall near 1, and precision equal to the base rate. The F1 scores of 0.55 to 0.79 in the full results table, and warnings before 187 of 189 failures, come from that, not from any skill. At these horizons ROC-AUC stays between 0.51 and 0.60 for every scorer.

Among all windows, one hour ahead, the only scorer that clearly beats chance is the number of errors in the past hour: precision 0.232 against a base rate of 0.127, F1 0.316. Failures come in clusters, so recent errors make another failure somewhat more likely. Its ROC-AUC of 0.628 is the highest in the study, tied with LogPulse's anomaly score on the same question. The trained model does worse (F1 0.228), and so does "failing now" (F1 0.226).

## Is it the pipeline or the data?

A test, `tests/test_prediction_study.py`, runs the same script on a synthetic BGL log where every failure is preceded, 20 to 40 minutes earlier, by a warning message that appears nowhere else. There the model warns before nearly every failure, with a median lead of 30 minutes and no false alarms. The pipeline finds a warning sign when there is one. On BGL, at this level of detail, there is no sign for it to find.

## What this means for LogPulse

Detection stays the product. On BGL the first visible sign of a failure is usually the failure itself, and that is exactly when detection and the risk score react. The prediction code is kept as a study: `prediction.GradientBoostingPredictor` implements the `FailurePredictor` interface, and `scripts/prediction_study.py` reproduces the numbers above. `analyze`, `report` and `watch` don't use it.

## Limits

- It is one dataset. BGL's alert tags cover many kinds of event, not only outages: the largest group, `KERNDTLB`, is 44% of tagged lines. Prediction might work better for one narrower kind of failure.
- Windows are 10 minutes long and the model looks back one hour. Slow warning signs, such as hardware degrading over days, would need a longer history.
- Higher numbers reported for BGL elsewhere can come from random splits or overlapping windows. Both let a model learn from the future. A split by time, as here, is what a real deployment faces.
