# Model card: Claim risk ranker

| | |
|---|---|
| Model | XGBoost classifier with 5 inputs (`models/production.joblib`) |
| Status | Promoted 2026-12-09 after manual approval; replaces the earlier 11-input model |
| Purpose | Order insurance claims for manual review |
| Data | Synthetic only, created by `src/generate_data.py` |

## Intended use

The model gives each claim a risk score from 0 to 1. Claims scoring 0.71 or more are labelled
`review_first`; all others are `standard`. The score only sets the order of the review queue.
A person decides every claim. The model must not approve, deny or delay a claim on its own.

This is a learning project. It is not a production fraud system and has never been tested on
real claims.

## Data

- **Source:** 8,025 synthetic claims (`data/claims.csv`), with known problems planted on purpose.
- **Quality check:** 35 rows were set aside: 25 duplicates and 10 negative claim amounts
  (0.44%, under the 2% limit). 40 rows with a missing age were reported as a warning and kept;
  age is not a model input.
- **Split by report date**, so the model is always tested on claims that came after the ones
  it learned from:

| Set | Claims | Fraud cases | Fraud rate | Report dates |
|---|---|---|---|---|
| Train | 4,794 | 502 | 10.5% | 2023-01-12 to 2024-08-22 |
| Validation | 1,598 | 143 | 8.9% | 2024-08-22 to 2025-01-15 |
| Test | 1,598 | 110 | 6.9% | 2025-01-15 to 2025-11-25 |

## Inputs

The model uses 5 inputs, all known when the claim is filed (`src/features.py`):

- claim amount
- claim amount divided by annual premium
- days from policy start to accident
- number of previous claims
- whether there was a witness

**Not used:** customer age, days from accident to report, and accident type. Tests showed they
carry no signal, and leaving out age removes an age-based fairness risk. The API still asks for
these fields and checks them, but they do not change the score.

The API rejects claims outside the allowed ranges, for example ages under 16 or above 110.

## Training

- XGBoost: 200 trees, depth 3, learning rate 0.03. Fraud cases were weighted about 8.5 times
  more heavily than normal claims, to make up for how rare fraud is.
- It was compared with a logistic regression baseline and chosen on validation PR-AUC:

| Model | Validation PR-AUC |
|---|---|
| Logistic regression (baseline) | 0.314 |
| **XGBoost (chosen)** | **0.524** |

- The cut-off of 0.71 was picked to maximise F1 on the validation set.

## Results on the test set

| Metric | This model (5 inputs) | Previous model (11 inputs) |
|---|---|---|
| ROC-AUC | **0.757** | 0.742 |
| PR-AUC (a random ranking would score about 0.069) | **0.315** | 0.292 |
| Precision | **0.367** | 0.357 |
| Recall | **0.264** | 0.227 |
| F1 | **0.307** | 0.278 |

These gains are small and within chance for a test set with 110 fraud cases. The change was
made for simplicity and fairness, not for accuracy.

At the 0.71 cut-off, 79 of the 1,598 test claims were labelled `review_first`:

| | Flagged | Not flagged |
|---|---|---|
| **Fraud** (110) | 29 | 81 |
| **Not fraud** (1,488) | 50 | 1,438 |

About 1 in 3 flagged claims was fraud, and about 1 in 4 fraud cases was flagged. Most fraud
(81 of 110) was not flagged, so reviewers must not treat `standard` as "safe".

Because the data is synthetic, the true fraud formula is known. On a comparable test set, that
formula scores ROC-AUC 0.797, which is the best any model could reach. The remaining gap is
mostly randomness built into the data, not a weakness of the model
([project guide, section 10](project_guide.md#10-follow-up-can-the-model-be-improved)).

## Limits and risks

- **Synthetic data:** these results say nothing about real-world performance.
- **Fraud rate changes over time:** it falls from 10.5% in training to 6.9% in test. The
  scores may need recalibrating as the rate moves.
- **Fairness:** age is no longer an input. Other inputs could still be linked to age or other
  personal traits, so check outcomes across groups before any real use.
- **Drift:** on 2026-12-09 the drift check on `data/claims_new.csv` flagged `claim_amount`
  (PSI 0.356) and `amount_to_premium` (PSI 0.316), and proposed retraining. A test in the
  project guide (section 9) found the earlier model still ranked these claims well, but
  review performance on new claims before relying on it.
- **Security:** the scoring API has no login. Run it only on your own machine. Load only
  model files you created yourself, because joblib files can run code.

## Approval

The candidate passed both automatic checks (data quality, and beating the baseline). It was
then approved by hand and copied to `models/production.joblib` on 2026-12-09, replacing the
11-input model promoted earlier the same day.
