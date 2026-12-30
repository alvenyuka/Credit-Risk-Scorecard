# Credit Risk Scorecard

A points system that tells a lender how risky a loan applicant is, and tells the applicant why they were declined. I built it from 307,511 past loans by Home Credit.

[![tests](https://github.com/alvenyuka/Credit-Risk-Scorecard/actions/workflows/ci.yml/badge.svg)](https://github.com/alvenyuka/Credit-Risk-Scorecard/actions/workflows/ci.yml)

![Bar chart of default rate by score group: highest for the lowest scores and falling steadily as the score rises](figures/default_rate_by_band.png)

**[Score an applicant yourself](https://credit-risk-alven.vercel.app)** in the live demo, or read the [notebook](https://nbviewer.org/github/alvenyuka/Credit-Risk-Scorecard/blob/main/Credit_Risk_Scorecard.ipynb).

## One applicant, start to finish

One applicant in my test group scored 530 points. The pass mark, if the lender approves the top 80%, is 540.6. So the answer is no, and the scorecard says why:

- 58.1 points lost on an external score (a rating from an outside source)
- 43.1 points lost on education level
- 27.5 points lost on the average of three external scores

A loan officer can check each of those lines by hand. I picked someone who did go on to default, but a low score is not proof: 79% of the people declined at this cut-off would have repaid.

## What it would save

I tested it on 61,503 applicants it had never seen. "Default" means Home Credit recorded payment difficulties.

| If the lender approves | Approved loans that default | Losses avoided | Good customers turned away |
|---|---:|---:|---:|
| Everyone | 8.1% | none | 0% |
| Top 90% | 6.0% | 29% | 8.0% |
| **Top 80%** | **4.9%** | **47%** | **17.2%** |
| Top 70% | 4.1% | 60% | 27.0% |

The external scores on their own would avoid 43.5% at the 80% cut-off, against 46.8% for the scorecard.

![Credit losses fall as the lender approves fewer of the lowest-scoring applicants](figures/lending_policy.png)

## How much of that is my model?

Less than I hoped. This is how well each option ranks the same applicants (AUC: 0.5 is a coin toss, 1.0 is perfect):

| Option | AUC |
|---|---:|
| Average of the external scores, no model | 0.716 |
| Simple regression on the application, external scores included | 0.747 |
| **This scorecard** | **0.754** |
| LightGBM, which has no points table to check | 0.781 |

The external scores do most of the work. My scorecard adds a little accuracy and, more usefully, reasons that anyone can add up.

## The data was messier than it looked

55,374 people had been "employed" for 1,000 years. It turned out to be a code for having no job, so I marked it as missing. The loan history had negative debts, four currencies, and 17 records updated *after* the application, which could have given the answer away. I rebuilt the model with all of those removed or marked missing. It chose the same 32 characteristics and scored the same.

## Choices I made

- **I gave up some accuracy rather than lose the points table.** LightGBM ranks better, but a declined customer is owed a reason they can follow.
- **Sex and marital status are not in the model.** US lending law (Regulation B) does not allow them in a credit decision.
- **Points move one way as a number rises, instead of following every bump in the data.** I merged ranges to get there, and a few safer groups lose points for it. I also dropped 15 characteristics whose points came out backwards, including age.

## Limits

- Every loan in the data had been approved, so new applicants could behave differently.
- There are no dates, so I could not test on a later period.
- The savings count losses on bad loans only, not the interest earned on good ones. The chart assumes the lender loses 45% of every defaulted loan (the "LGD" in its title). A different share would change the amounts, not the percentages.
- The 43.1 points for education are measured against a group of only 124 people. Against higher education it would be 14.9, and would not make the top three reasons.
- Nobody publishes how the external scores are made. Education and occupation could also hide bias I have not tested for.

<a name="reproduce"></a>

## How to run it

Download the CSV files from [Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk) into `data/`.

```bash
pip install -r requirements.txt
python -m pytest             # tests, no data needed
python src/run_pipeline.py   # builds and tests the scorecard, 15 to 20 minutes
```

The [technical notes](docs/TECHNICAL_NOTES.md) cover the method, the validation results and the bugs I fixed. My weekly build log is in [`notes/`](notes/README.md).

## License

MIT, see [LICENSE](LICENSE). Data: [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) on Kaggle.

Alven Yuka · [LinkedIn](https://www.linkedin.com/in/alven-yuka-610b78174/) · [Email](mailto:alvenyuka2@gmail.com)
