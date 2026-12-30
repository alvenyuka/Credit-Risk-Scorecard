# Credit Risk Scorecard

A points system that tells a lender how risky a loan applicant is, and tells the applicant why they were declined. I built it from 307,511 past loans by Home Credit.

[![tests](https://github.com/alvenyuka/Credit-Risk-Scorecard/actions/workflows/ci.yml/badge.svg)](https://github.com/alvenyuka/Credit-Risk-Scorecard/actions/workflows/ci.yml)

![Bar chart of default rate by score group: highest for the lowest scores and falling steadily as the score rises](figures/default_rate_by_band.png)

**[Score an applicant yourself](https://credit-risk-alven.vercel.app)** in the live demo, or read the [notebook](https://nbviewer.org/github/alvenyuka/Credit-Risk-Scorecard/blob/main/Credit_Risk_Scorecard.ipynb).

## One applicant, start to finish

One applicant in my test group scored 530 points. The pass mark, if the lender approves the top 80%, is 540.6. So the answer is no, and the scorecard says why:

- 58.1 points lost on an external credit score
- 43.1 points lost on education level
- 27.5 points lost on the average of three external scores

This applicant did go on to default. Most models can give a "no". The point of a scorecard is that a loan officer can check each of those lines with a pencil.

## What it would save

I tested it on 61,503 applicants it had never seen. "Default" means Home Credit recorded payment difficulties.

| If the lender approves | Approved loans that default | Losses avoided | Good customers turned away |
|---|---:|---:|---:|
| Everyone | 8.1% | none | 0% |
| Top 90% | 6.0% | 29% | 8.0% |
| **Top 80%** | **4.9%** | **47%** | **17.2%** |
| Top 70% | 4.1% | 60% | 27.0% |

![Credit losses fall as the lender approves fewer of the lowest-scoring applicants](figures/lending_policy.png)

## How much of that is my model?

Less than I hoped. This is how well each option ranks the same applicants (AUC: 0.5 is a coin toss, 1.0 is perfect):

| Option | AUC |
|---|---:|
| Average of the external scores, no model | 0.716 |
| Simple regression on the application form | 0.747 |
| **This scorecard** | **0.754** |
| LightGBM, which cannot give reasons | 0.781 |

The external scores do most of the work. My scorecard adds a little accuracy and, more usefully, a reason for every decision.

## The data was messier than it looked

55,374 people had been "employed" for 1,000 years. It turned out to be a code for having no job, so I marked it as missing. The loan history had negative debts, four currencies, and 17 records updated *after* the application, which could have given the answer away. I rebuilt the model without all of those. It chose the same 32 characteristics and scored the same.

## Choices I made

- **I gave up some accuracy rather than lose the reasons.** LightGBM ranks better, but a declined customer is owed an explanation.
- **Sex and marital status are left out, not just checked.** US lending law does not allow them.
- **Safer answers always earn more points, even where the data did not agree.** I merged ranges and dropped 15 characteristics to make that true. Age was one of them.

## Limits

- Every loan in the data had been approved, so new applicants could behave differently.
- There are no dates, so I could not test on a later period.
- The savings assume 45% of each defaulted loan is lost, and ignore the interest earned on good ones.
- The best education group has only 124 people in it, so the 43.1 points above are shakier than they look.
- Nobody publishes how the external scores are made. Education and occupation could also hide bias I have not tested for.

## How to run it

Download the CSV files from [Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk) into `data/`.

```bash
pip install -r requirements.txt
python -m pytest             # tests, no data needed
python src/run_pipeline.py   # builds and tests the scorecard, 15 to 20 minutes
```

The [technical notes](docs/TECHNICAL_NOTES.md) cover the method, the validation findings and the bugs I fixed. My weekly build log is in [`notes/`](notes/README.md).

## License

MIT, see [LICENSE](LICENSE). Data: [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) on Kaggle.

Alven Yuka · [LinkedIn](https://www.linkedin.com/in/alven-yuka-610b78174/) · [Email](mailto:alvenyuka2@gmail.com)
