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

## How I built it

1. **Inspected the data.** It was messier than it looked. 55,374 people had been "employed" for 1,000 years. It turned out to be a code for having no job, so I marked it as missing. The loan history had negative debts, four currencies, and 17 records updated *after* the application, which could have given the answer away. I left those in at first and tested them in step 7.
2. **Added each person's history.** Six more tables hold past loans and payments, with many rows per person. I rolled each one up to a single row, such as how late someone usually pays. Together with the application itself, that gave 62 characteristics to choose from.
3. **Set aside 20% of the applicants.** No model learned from them.
4. **Grouped the answers into ranges.** Each range gets a number for how safe it is, called Weight of Evidence: above zero is safer than average, below zero is riskier. For numbers, where the risk zigzagged from one range to the next, I merged neighbours until it moved one way.
5. **Cut the 62 down to 32.** A characteristic had to separate good customers from bad (53 left), not copy another one (47 left), and give more points to safer people (32 left).
6. **Turned the model into points.** The model is a logistic regression, which adds up a weight for each answer. I wrote it from scratch to be sure I understood it, and its predictions match a standard library's almost exactly. At 600 points, about 20 people repay for every 1 who defaults, and every 40 points doubles that.
7. **Checked the result.** Of the lowest-scoring tenth, 26.4% defaulted. Of the highest, 1.3% did. I also rebuilt everything with the odd loan records removed or marked missing. It chose the same 32 characteristics and scored the same, so the published model still includes them.

This is what can move a score most, and how one external score (`EXT_SOURCE` in the chart) turns into points:

![Left, the ten characteristics that can move a score most, led by two external scores. Right, the points for each range of the third external score, rising from negative to positive, with a small loss when the score is missing](figures/points_by_bin.png)

## Choices I made

- **I gave up some accuracy rather than lose the points table.** LightGBM ranks better, but a declined customer is owed a reason they can follow.
- **Sex and marital status are not in the model.** US lending law (Regulation B) does not allow them in a credit decision.
- **Points move one way as a number rises, instead of following every bump in the data.** A few safer groups lose points for it. I also dropped 15 characteristics, including age, because their points came out backwards.

## Limits

- Every loan in the data had been approved, so new applicants could behave differently.
- No model learned from the test applicants, but I compared models on them, took the score cut-offs from them, and had seen their results when I set one of the filters. Expect new data to do slightly worse.
- There are no dates, so I could not test on a later period.
- The savings count losses on bad loans only, not the interest earned on good ones. The chart assumes the lender loses 45% of every defaulted loan (the "LGD" in its title). A different share would change the amounts, not the percentages.
- The 43.1 points for education are measured against a group of only 124 people. Against higher education it would be 14.9, and would not make the top three reasons.
- Nobody publishes how the external scores are made, or says when they were obtained. If that was after the loan decision, these results are too good.
- Education and occupation could hide bias I have not tested for.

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
