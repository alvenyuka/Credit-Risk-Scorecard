# Credit Risk Scorecard

A lender can use this scorecard to judge how likely a loan applicant is to struggle with repayment, and to tell them why they were declined. I built it from 307,511 past loans by Home Credit.

[![tests](https://github.com/alvenyuka/Credit-Risk-Scorecard/actions/workflows/ci.yml/badge.svg)](https://github.com/alvenyuka/Credit-Risk-Scorecard/actions/workflows/ci.yml)

![Bar chart of default rate by score group: 26.4% of the lowest-scoring applicants defaulted, falling to 1.3% of the highest-scoring](figures/default_rate_by_band.png)

**Try it:** [credit-risk-alven.vercel.app](https://credit-risk-alven.vercel.app). Fill in an applicant and watch the points add up.

## The problem

Lend to someone who cannot repay and you lose money. Turn away someone who would have repaid and you lose a good customer, who also deserves to know the reason.

A scorecard works like an exam. Each answer on the application earns points, and a high total means lower risk. Because every answer has its own points, the lender can show exactly where an applicant lost marks.

## What I found

I kept 61,503 applicants aside, built the scorecard without them, then used them to test it. "Default" here means Home Credit recorded that the customer had payment difficulties.

**1. Does the score separate good borrowers from risky ones?** Yes. In the lowest-scoring tenth, 26.4% defaulted. In the highest-scoring tenth, only 1.3% did.

**2. How much money could it save?** If the lender approved only the top 80% of these applicants, credit losses would fall by 47%. The cost is that 17.2% of the people who would have repaid are turned away.

**3. Would another model do better?** A little. LightGBM, which is stronger but hard to explain, scored 0.781 against 0.754 for my scorecard. (The measure is AUC: 0.5 is guessing, 1.0 is perfect.) A basic model scored 0.7467, so the main thing the scorecard adds is a clear reason for each decision.

| If the lender approves | Share of approved loans that default | Losses avoided | Good borrowers turned away |
|---|---:|---:|---:|
| Everyone | 8.1% | none | 0% |
| Top 90% | 6.0% | 29% | 8.0% |
| Top 80% | 4.9% | 47% | 17.2% |
| Top 70% | 4.1% | 60% | 27.0% |

![Credit losses fall as the lender approves fewer of the lowest-scoring applicants](figures/lending_policy.png)

## How I built it

1. I inspected the data. Each applicant appears once, but more than half of the columns have gaps, mostly details about the person's building. One column said some people had been employed for 365,243 days, about 1,000 years.
2. I cleaned it. That number was a placeholder, so I marked it as missing. I kept the gaps as their own group, because a missing answer can also say something about risk.
3. I built a basic model first, to have something to beat.
4. I added each person's borrowing history from six other tables.
5. I grouped each characteristic into ranges and measured how risky each range is.
6. I cut 62 characteristics down to the 32 that were useful and made sense.
7. I fitted a logistic regression, which weighs up each characteristic, and turned the weights into points.

The [notebook](https://nbviewer.org/github/alvenyuka/Credit-Risk-Scorecard/blob/main/Credit_Risk_Scorecard.ipynb) walks through this with every output shown.

## Choices I made

- **I built a scorecard instead of using the most accurate model.** The accuracy I gave up is small, and every decline comes with a reason.
- **Sex and marital status are not used at all.** US lending law does not allow them in credit decisions.
- **A missing answer gets its own points rather than a guessed value.** Having no credit record can itself say something about risk.

## Limits

- Every loan in the data had already been approved. Results on new applicants could differ.
- The data has no dates, so I could not test it on a later period.
- The savings assume the lender loses 45% of each defaulted loan and ignore the interest earned on good loans.
- The strongest signals are external credit scores, and how those are calculated is not published.

<a name="reproduce"></a>

## How to run it

Download the CSV files from [Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk) into `data/`.

```bash
pip install -r requirements.txt
python -m pytest             # runs the tests, no data needed
python src/run_pipeline.py   # builds and tests the scorecard, 15 to 20 minutes
```

## Where things are

Start with `Credit_Risk_Scorecard.ipynb`. The code is in `src/`, the results are in `outputs/`, and my weekly build log is in `notes/`. For the full method (WoE, IV, KS, calibration), see the [technical notes](docs/TECHNICAL_NOTES.md).

## License

MIT, see [LICENSE](LICENSE). Data: [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) on Kaggle.

Alven Yuka · [LinkedIn](https://www.linkedin.com/in/alven-yuka-610b78174/) · [Email](mailto:alvenyuka2@gmail.com)
