# Risk-score ablation study

The risk score adds up six signals. Two come from the machine-learning detector (the anomaly score, and anomalous windows in a row). The other four are simple rules: error rate, critical events, repeated failures and never-seen templates. This study leaves out one signal at a time and measures what is lost.

The short answer: which half matters depends on the log. On BGL the rules do the work and the detector adds nothing measurable. On HDFS the detector does the work and the rules find nothing without it.

The numbers come from `scripts/risk_ablation.py`, which writes [results/ablation.md](../results/ablation.md) and [results/ablation.json](../results/ablation.json).

## Setup

- **BGL:** default settings, 5-minute windows every minute. Trained on the first 60% of the lines, tested on the rest (52,305 windows, 3,978 labelled).
- **HDFS:** one window per block, with the same split and labels as `logpulse benchmark` (230,025 test sessions, 5,680 anomalous).
- **Two training sets each:** everything, incidents included, as with a real unlabelled log; and healthy windows only.
- A window counts as flagged when its risk is MODERATE (30) or higher.

Leaving out a signal also lowers every total, so F1 at a fixed cut-off of 30 can drop just because the cut-off is now too high. PR-AUC doesn't depend on a cut-off, so both are reported. The intervals are 95%, from resampling whole days (BGL) or hours (HDFS). HDFS has only 8 hours of test sessions, so its intervals are rough.

## Results

F1 at MODERATE or above, with PR-AUC in brackets:

| Signals | BGL, all data | BGL, healthy | HDFS, all data | HDFS, healthy |
|---|---|---|---|---|
| All six | 0.695 (0.692) | 0.716 (0.802) | 0.011 (0.035) | 0.622 (0.928) |
| Without the detector's two signals | 0.714 (0.744) | 0.743 (0.801) | 0.000 (0.030) | 0.000 (0.258) |
| Without error rate | 0.197 (0.703) | 0.361 (0.730) | 0.011 (0.035) | 0.622 (0.928) |
| Without critical events | 0.483 (0.547) | 0.603 (0.656) | 0.011 (0.035) | 0.622 (0.928) |
| Without repeated failures | 0.697 (0.701) | 0.719 (0.807) | 0.011 (0.035) | 0.622 (0.928) |
| Without never-seen templates | 0.684 (0.595) | 0.697 (0.693) | 0.011 (0.035) | 0.622 (0.925) |
| Without windows in a row | 0.695 (0.708) | 0.716 (0.806) | 0.011 (0.035) | 0.622 (0.928) |

The first cell repeats the earlier validation (DECISIONS #21) exactly.

## What it means

- **On BGL the detector doesn't help the score.** Without it F1 is slightly higher, but the interval for the change (-0.003 to +0.055) includes zero. BGL's labelled lines are mostly logged as fatal errors, so a rule that counts errors is close to the label itself.
- **Critical events and never-seen templates matter on BGL.** Both lower PR-AUC when removed, with intervals clear of zero.
- **Error rate matters mainly for reaching the cut-off.** Without it F1 falls to 0.197, but PR-AUC doesn't fall on the all-data model. It supplies points more than it improves the ranking.
- **On HDFS only the detector works.** Bad blocks usually log no errors. They have missing or odd combinations of ordinary messages, which is what PCA picks up. With a healthy training log, the score goes from 0.622 to 0.000 without the detector.
- **The detector needs healthy training data.** Trained on HDFS with its incidents included, it finds almost nothing (recall 0.006), and no rule makes up for it. For logs like that, training on a healthy period isn't optional.
- **Repeated failures and windows in a row never helped** on either dataset. Windows in a row can't score on HDFS at all, since it is always 0 for sessions.

## What was not changed

The weights stay as they are. Changing them now would tune them on the test data, and the two datasets disagree about which signals matter. A fair change would be chosen on a validation period and confirmed on a third log source.

The detector and the rules fail on different kinds of log, which is the case for keeping both in one score.
