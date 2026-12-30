# Technical notes

The method, the validation results and the problems behind the [README](../README.md). Figures come from `outputs/results.json`, `outputs/business_impact.json`, `outputs/challengers.json` and `outputs/notebook_run.json`.

## Results

Measured on a random 20% of applicants, held back and never used to fit the model. The 95% bootstrap interval for the AUC is 0.747 to 0.761.

| Measure (holdout of 61,503) | Value | What it means |
|---|---:|---|
| AUC | 0.754 | The chance that a defaulter scores worse than someone who repaid. 0.5 is a coin flip, 1.0 is perfect. |
| KS | 0.381 | The widest gap between the share of defaulters and the share of repayers scoring below the same cut-off. |
| Gini | 0.508 | AUC rescaled to run from 0 to 1 (2 x AUC - 1). |
| Mean score, repaid vs defaulted | 594 vs 542 | Scores run from 389 to 787 on the holdout. |
| Good-to-bad odds near 600 points | 20.2 observed, 20.0 designed | Applicants scoring 580 to 620 repaid about 20 for every 1 who defaulted, as the scale intends. |
| Score stability, training vs holdout (PSI) | 0.0002 | Population Stability Index: how far the score distribution moved between two groups (under 0.1 is usually read as stable). Both are random slices of one file, so near 0 is expected and says nothing about drift. |

Money table, produced by `src/business_impact.py` into `outputs/business_impact.json`. Credit loss is the credit amount of each approved loan that defaulted, times a loss given default (the share of the amount lost when a borrower defaults) of 45%. The 45% is illustrative, borrowed from the Basel foundation internal-ratings-based supervisory value for senior unsecured claims on banks and other financial institutions; Basel sets none for consumer loans, where a bank estimates its own. One flat LGD scales every policy's loss equally, so the loss-avoided percentages do not depend on it, only the amounts in billions (in Home Credit's own, unstated currency). "Approve everyone" means every loan in this already-granted book (see Limits). "Defaulted" is the payment-difficulty flag and many flagged loans cure, so the amounts are an upper bound; use the percentages.

| Policy | Approved | Default rate among approved | Credit loss | Loss avoided | Good borrowers declined |
|---|---:|---:|---:|---:|---:|
| Approve everyone | 61,503 | 8.1% | 1.25 bn | n/a | 0% |
| Approve top 90% (score 514.2 or more) | 55,353 | 6.0% | 0.89 bn | 29% | 8.0% |
| Approve top 80% (score 540.6 or more) | 49,202 | 4.9% | 0.66 bn | 47% | 17.2% |
| Approve top 70% (score 560.3 or more) | 43,052 | 4.1% | 0.50 bn | 60% | 27.0% |

The right cut-off weighs the profit on a good loan against the loss on a bad one, which this table lets a credit committee price.

![Credit loss on the holdout by approval policy, falling from 1.25 billion when approving everyone to 0.50 billion at a 70% approval rate](../figures/lending_policy.png)

*Loss falls fastest between approving everyone and approving 80%. After that each step declines more good borrowers for less loss removed.*

### Against simpler and stronger models

| Model | Holdout AUC | Gives reasons |
|---|---:|---|
| Average of the external scores, no model | 0.716 | One |
| Logistic regression, application table only (external scores included) | 0.747 | No points table |
| Scorecard | 0.754 | Yes |
| LightGBM on the same 62 candidates | 0.781 | No points table |

The scorecard's lead over the application-only regression is 0.007 (95% paired bootstrap interval 0.005 to 0.010). It is real but small, because the strongest characteristics, the external scores, are already in the application table. Ranking by them alone and approving 80% avoids 43.5% of the losses and declines 17.6% of good borrowers, against 46.8% and 17.2% for the scorecard. Of the 12,301 applicants the scorecard declines there, 79% repaid.

## Data

The [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) files from Kaggle, under the competition rules: 307,511 applications with a known outcome, 8 tables of which 7 are used. They are not committed. These figures are not Kaggle leaderboard scores.

What I found while inspecting them:

- `DAYS_EMPLOYED` is 365,243 for 55,374 applicants with no job. Set to missing, with its own points.
- `bureau.csv` has 8,418 negative debts, 257,669 missing ones, 1,408 loans outside the main currency and 17 records updated after the application.
- `previous_application.csv` has 392,402 applications for an amount of zero, most of them cancelled.

The published model leaves the last two groups in. Rebuilding it with those bureau loans removed, and negative debts and zero amounts marked as missing, gives the same 32 characteristics and an AUC of 0.75396 against 0.75397 (last test in the notebook).

## Method

1. **Check the target and the odd values.** `src/io_raw.py` loads the application table. Of the applicants, 282,686 repaid and 24,825 defaulted (8.1%), so plain accuracy would mislead (approving everyone is 91.9% "accurate"). I judge models by AUC instead. One field, `DAYS_EMPLOYED`, holds 365,243 days (about 1,000 years) for pensioners and the unemployed. I found it in the summary statistics and set it to missing (`src/baseline_features.py`).

2. **A simple baseline.** `src/baseline_model.py` fits an ordinary logistic regression (a model that turns weighted inputs into a probability) on the application table only. On the same holdout it reaches AUC 0.7467, printed by the notebook (`application-only benchmark AUC`). My August 2026 build log recorded 0.7487 for an earlier run (`notes/week6_log.md`) that was not kept. Every later step has to beat this.

3. **Bin each characteristic and replace it with Weight of Evidence.** Weight of Evidence (WoE) compares, for one group of applicants (a bin), its share of all repayers with its share of all defaulters, on a log scale. Positive means safer than average, negative means riskier. Numeric characteristics are first cut into ten bins of equal size, text characteristics get one bin per level, and missing values get their own bin. Code: `src/woe_iv.py`.

   ![Weight of Evidence by bin of the external credit score average: negative for low scores, rising to positive for high scores](../figures/woe_ext_source_mean.png)

   *Low external score bins are riskier than average (red), high ones safer (blue).*

4. **Coarse classing.** With equal-size bins the points can jump up and down as a value rises, which is hard to explain and may only be noise. Coarse classing merges neighbouring bins until the default rate moves in one direction only. Code: `fit_monotone_bins` in `src/woe_iv.py`.

   ![Two panels of Weight of Evidence for the yearly repayment as a share of the loan: ten zig-zagging bins before merging, a few steadily falling bins after](../figures/coarse_classing.png)

   *The merged version always falls. The price: the safer group on the far right now loses points.*

5. **Add history from six more tables.** `src/relational_features.py` rolls bureau records (and their monthly balances), previous applications, cash-loan and point-of-sale balances, instalments and credit-card balances up to one row per applicant. With the application fields that gives 62 candidate characteristics.

6. **Three gates cut 62 characteristics to 32.** Each gate is a checkable rule. Code: `src/fit_model.py`, called by `src/run_pipeline.py`.
   - **Information value gate.** Information Value (IV) sums, over all bins, how far the repayer and defaulter distributions differ. Below 0.01 means the characteristic barely separates the two groups. This leaves 53.
   - **Correlation gate.** Of any two characteristics correlated above 0.9 (they say the same thing), keep the one with the higher IV. This leaves 47.
   - **Sign gate.** In a scorecard every characteristic should give more points to its safer bins. A positive model coefficient on WoE does the reverse. Any characteristic that turns positive is removed and the model refitted. This leaves 32, and every remaining coefficient is negative.

   Sex and marital status never enter the candidate list, because the US Equal Credit Opportunity Act and Regulation B do not allow them in a credit decision (`tests/test_fair_lending.py` checks this). Adding them back would raise AUC only from 0.7540 to 0.7553 (`prohibited_basis_ablation` in `results.json`). The same rules forbid scoring age against anyone aged 62 or over, which every build checks. Family size and number of children could stand in for marital status, and both fail the information value gate.

7. **Logistic regression written from scratch.** `src/from_scratch_lr.py` fits the model by gradient descent (repeated small steps downhill on the error). On the final model its predictions correlate with scikit-learn's at 0.999999 and the largest coefficient difference is 0.0023 (`results.json`). The AUC, KS, Gini and PSI functions in `src/metrics_scratch.py` are checked against scikit-learn and scipy in `tests/`.

8. **Turn the model into points.** `src/scorecard.py` rescales the model so that 600 points means good-to-bad odds of 20 to 1, and every 40 points doubles those odds ("points to double the odds", PDO): 20 to 1 at 600 points, 40 to 1 at 640. Each bin of each characteristic then carries a fixed number of points. The full table is `outputs/scorecard_points.json`.

   ![Left, the ten characteristics that can move a score most, led by two external scores. Right, points by bin for the third external score, from negative to positive](../figures/points_by_bin.png)

   *On the right, each bar is what an applicant gains or loses for landing in that bin.*

9. **Validate on the held-back 20%.** The holdout never fits a model. `src/run_pipeline.py` writes every holdout figure to `outputs/results.json`. Calibration compares predicted with observed default rates in ten equal groups of applicants, and the largest gap is 0.40 percentage points. Sorted by score, 26.4% of the lowest tenth defaulted and 1.3% of the highest.

   ![ROC curve with AUC 0.754 on the left, and on the right the two cumulative score distributions whose largest gap is KS 0.381 at 571 points](../figures/roc_and_ks.png)

   *The further the ROC curve bows above the diagonal, the better the ranking. On the right, the largest gap between the two lines is the KS.*

   ![Predicted against observed default rate for ten groups, points sitting close to the diagonal](../figures/calibration.png)

   *Points on the diagonal mean the score can be read as a probability.*

10. **Reason codes and an approval policy.** For a decline, the reasons are the characteristics where the applicant lost the most points against the best possible bin (`reason_codes` in `src/scorecard.py`). For a defaulted holdout applicant who scored 530, below the 540.6 cut-off of the 80% policy, the top reasons were the third external credit score, `EXT_SOURCE_3` (58.1 points below the best bin), the education level, `NAME_EDUCATION_TYPE` (43.1), and the average of the three external scores, `EXT_SOURCE_MEAN` (27.5).

11. **Benchmark against a black-box model.** `src/challengers.py` fits LightGBM on the same 62 candidates. It also settled coarse classing under a rule fixed beforehand: adopt it if it costs at most 0.005 AUC on a validation slice of the development data. It cost 0.0029, so I adopted it. On the holdout the equal-size-bin scorecard scored AUC 0.7585, the adopted coarse-classed one 0.7540 and LightGBM 0.7808: a gap of 0.027 to the published scorecard and 0.022 to the equal-size-bin one (`interpretability_price_holdout_auc` in `outputs/challengers.json`).

## Problems I hit

- **A KS bug under tied scores.** My first KS code was off by about 0.0016 when many applicants shared a score: it read the gap inside a block of ties. I found it by checking against `scipy.stats.ks_2samp`. The fix computes one row per distinct score first, and it now matches scipy exactly (`notes/week7_log.md`).
- **Comparing two different models.** My from-scratch regression seemed to disagree with scikit-learn, which weighted classes to balance them while mine did not. Balanced weighting counts each defaulter about 11.4 times as much as a repayer, the ratio by which repayers outnumber defaulters (`train_good_to_bad_odds` in `results.json`). After I added the weighting, the correlation between the two models' predictions rose from 0.905 to 0.999997 in that build (`notes/week8_log.md`). On the final model it is 0.999999.
- **Characteristics that gave points to riskier bins.** A flag for the 365,243-day placeholder and the missing bin of years employed describe the same pensioners. Fitted together they got opposite signs, so a lower-risk group became a reason for decline. I dropped the flag and added the sign gate: 15 characteristics, including age, the credit amount and the number of bureau records, took a positive coefficient once correlated characteristics were in the model and are now removed. A check that every coefficient is negative runs on every build (commit `9efc5ec`, `sign_gate_removed` in `results.json`).
- **Zig-zagging bins.** With equal-size bins, the monotonicity check found only 14 of 31 numeric characteristics on the validation slice had points moving one way. After coarse classing, all 27 numeric characteristics in the final model do (`outputs/challengers.json`, commit `1178122`).
- **600 points did not mean 20 to 1.** The week 9 review of my own scale found that I had assumed 20 to 1 at 600 points while the population's odds were about 11.4 to 1 (`notes/week9_log.md`). A model fitted with those balanced weights is centred on a 50/50 mix of repayers and defaulters, not the actual 8.1%. I moved the intercept (the model's starting level) from -0.0054 to -2.4379 so the scale means what it says. Odds near 600 points are then 20.2 to 1 observed against 20.0 designed (`results.json`, commit `9efc5ec`).

## Limits

The most serious comes first. I reviewed my own model, so it still needs an independent check before anyone lends with it.

- **Random, not time-based, validation.** There are no application dates, so I could not test on a later period. Behaviour on a future population, and whether the score drifts, is untested.
- **An already-approved book.** Every row is a loan Home Credit granted. Refused applicants have no outcome and are not in the data, and probably default more often. So the loss cuts are measured within this approved book; scoring new applicants would need reject inference (estimating refused applicants' outcomes) or a test on through-the-door data (everyone who applies).
- **The holdout is reused.** No model learns from it, but the score cut-offs in the money table come from it, every model comparison uses it, and I chose the information value threshold with its results in view. Expect new data to do slightly worse.
- **Loss side only.** The money table uses one flat 45% loss given default and ignores interest earned on good loans.
- **Home Credit's default flag, not a regulatory default.** `TARGET` marks Home Credit's own "payment difficulties" (late on at least one of the first instalments), not the 90-days-past-due backstop of Basel's default definition (alongside unlikeliness to pay) and of IFRS 9's rebuttable presumption (IFRS 9: the accounting standard for loan-loss provisions). The probability here is a probability of that flag.
- **Possible stand-ins for protected characteristics.** Education, occupation and employer type can stand in for things a lender must not use. That needs a disparate-impact test, which I have not done.
- **A thin education bin.** The highest education points rest on 124 training applicants with an academic degree, so points lost on education are overstated: the 43.1 in the example would be 14.9 against higher education, too few to be one of the three reasons given. Merging that level with higher education is the fix, and it needs a re-fit.
- **Probability of default only, over one horizon.** An IFRS 9 provision also needs lifetime PD curves, a significant-increase-in-credit-risk test to move loans between stages, forward-looking scenarios, and loss-given-default and exposure-at-default models.
- **Opaque strongest reasons.** The strongest reasons are often `EXT_SOURCE_1` to `EXT_SOURCE_3`, external scores whose construction is not published, so such a reason says where an applicant lost points, not why. When they were obtained is not documented, so their availability at application time is assumed. Their average is strong enough to trip this project's own "check for leakage" warning (`iv_strength` in `src/woe_iv.py`). If they were drawn after the decision, the results here would be too good.

## How to run

```bash
pip install -r requirements.txt   # numpy, pandas, scikit-learn, scipy, matplotlib, pyarrow, pytest, notebook tools
pip install lightgbm              # optional: only src/challengers.py needs it, and it is not in requirements.txt
python -m pytest                  # 88 tests, no data needed
# put application_train.csv and the six history CSVs in data/ (application_test.csv is not used)
python src/run_pipeline.py        # fit, score, validate, write outputs/ (15 to 20 minutes the first time)
python src/make_figures.py        # score distribution and default rate by band
python src/business_impact.py     # money table and policy charts
python src/challengers.py         # coarse classing and LightGBM comparison (about 15 minutes)
```

The notebook `Credit_Risk_Scorecard.ipynb` starts from the raw CSVs, shows the reasoning step by step and fits the model with the tested functions in `src/`. It takes about ten minutes. Edit `build_notebook.py`, not the notebook. Model figures come from the run of 2026-10-19 (commit `e683632`), which gave the same results as the earlier run of 2026-10-06. The simple baselines and the data checks come from the notebook run recorded in `outputs/notebook_run.json`.
