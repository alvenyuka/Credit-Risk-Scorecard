"""Write Credit_Risk_Scorecard.ipynb. Edit this file, not the notebook, then run:

    python build_notebook.py
    jupyter nbconvert --to notebook --execute Credit_Risk_Scorecard.ipynb \
        --output Credit_Risk_Scorecard.ipynb --ExecutePreprocessor.timeout=3600
"""
import nbformat as nbf

cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md("""
# Credit risk scorecard

A lender gets a loan application and has to say yes or no. If the answer is no, the applicant deserves a reason. I wanted a
model that ranks applicants by risk and can always say why, so I built a scorecard: every answer on the application earns
points, and the total decides.

I used 307,511 past loans from [Home Credit](https://www.kaggle.com/competitions/home-credit-default-risk), 8.1% of which ran
into payment difficulties.

**Result.** On 61,503 applicants the scorecard had never seen, its AUC is 0.754. (AUC is the chance that a defaulter scores
worse than someone who repaid. A coin toss gets 0.5.) Approving only the top 80% would avoid 47% of the credit losses and
turn away 17.2% of the people who would have repaid. Three outside scores that came with the data do most of that work.
""")

md("""
## What is wrong with the data?

The main table has one row per application. I read it as it comes and look for trouble before using any of it.
""")

code("""
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, "src")    # the tested functions of this project

RUN_STARTED = time.time()
BLUE, RED, GREY = "#2b6cb0", "#c0392b", "#718096"
sns.set_theme(style="whitegrid", rc={"axes.grid.axis": "y"})
pd.set_option("display.width", 130)
""")

code("""
app = pd.read_csv("data/application_train.csv")
print(f"{len(app):,} applications, {app.shape[1]} columns")
app.iloc[:5, :12]
""")

code("""
missing = app.isna().mean()
print("applicants listed twice:       ", app["SK_ID_CURR"].duplicated().sum())
print("columns with gaps:             ", (missing > 0).sum())
print("columns more than half empty:  ", (missing > 0.5).sum())
app[["AMT_INCOME_TOTAL", "AMT_CREDIT", "DAYS_BIRTH", "DAYS_EMPLOYED", "OWN_CAR_AGE", "CNT_CHILDREN"]].describe().round(0)
""")

md("""
Days are counted backwards from the application, so they should be negative. The largest `DAYS_EMPLOYED` is +365243, which is
1,000 years in the future. The largest income is 117 million, and somebody has a 91-year-old car.
""")

code("""
no_job_date = app["DAYS_EMPLOYED"] == 365243
print(f"{no_job_date.sum():,} applicants have the value 365243. Who are they?")
print(app.loc[no_job_date, "NAME_INCOME_TYPE"].value_counts().to_string())

print("\\nincomes above 10 million:", (app["AMT_INCOME_TOTAL"] > 1e7).sum())
old_cars = app.loc[app["OWN_CAR_AGE"] > 60, "OWN_CAR_AGE"]
print(f"cars over 60 years old: {len(old_cars):,}, of which {old_cars.isin([64, 65]).sum():,} are exactly 64 or 65")
""")

md("""
365243 is a code for "no job": nearly everyone who has it is a pensioner. The 64 and 65 year old cars look like a code too, but
nothing in the documentation explains them.

### The credit history tables

Six more files hold each applicant's past loans. I check the ones I will take amounts and dates from.
""")

code("""
bureau = pd.read_csv("data/bureau.csv", usecols=[
    "SK_ID_CURR", "SK_ID_BUREAU", "CREDIT_ACTIVE", "CREDIT_CURRENCY", "DAYS_CREDIT", "DAYS_CREDIT_UPDATE",
    "CREDIT_DAY_OVERDUE", "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT"])

print(f"{len(bureau):,} loans from other lenders")
print(f"debt below zero:                {(bureau['AMT_CREDIT_SUM_DEBT'] < 0).sum():,}")
print(f"debt missing:                   {bureau['AMT_CREDIT_SUM_DEBT'].isna().sum():,}")
print(f"not in the main currency:       {(bureau['CREDIT_CURRENCY'] != 'currency 1').sum():,}")
print(f"updated after the application:  {(bureau['DAYS_CREDIT_UPDATE'] > 0).sum():,}")
""")

code("""
previous = pd.read_csv("data/previous_application.csv",
                       usecols=["SK_ID_CURR", "NAME_CONTRACT_STATUS", "AMT_APPLICATION", "AMT_CREDIT"])
zero_amount = previous["AMT_APPLICATION"] == 0
print(f"{len(previous):,} earlier applications to Home Credit, {zero_amount.sum():,} of them for an amount of zero")
print(previous.loc[zero_amount, "NAME_CONTRACT_STATUS"].value_counts().to_string())
""")

md("""
The line that worries me most is "updated after the application". A record changed after the decision could contain the answer,
which would make the model look better than it is. Luckily there are only 17.

### What I do about it

| What I found | What I do | Why |
|---|---|---|
| 55,374 people "employed" for 365,243 days | Mark as missing | It is a code for having no job |
| 67 of 122 columns have gaps | Give "missing" its own points | No answer can also say something about risk |
| Three incomes above 10 million | Keep | Incomes are grouped into ranges, so one huge value cannot pull the model |
| 3,339 cars over 60 years old | Keep | They fall in the top range. I treat them as unexplained |
| Negative debts, four currencies, zero amounts, 17 late updates | Leave in, then test | I rebuild the model without them [below](#Did-the-messy-history-matter?) and compare |
| Sex and marital status | Never use | US lending law does not allow either in a credit decision |

## Who defaults?
""")

code("""
print(f"repaid {(app['TARGET'] == 0).sum():,}, defaulted {(app['TARGET'] == 1).sum():,}, default rate {app['TARGET'].mean():.1%}")

external = app[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]].mean(axis=1)
years_employed = -app["DAYS_EMPLOYED"].where(~no_job_date) / 365.25
credit_to_income = app["AMT_CREDIT"] / app["AMT_INCOME_TOTAL"]

groups = {
    "Age": pd.cut(-app["DAYS_BIRTH"] / 365.25, [20, 30, 40, 50, 60, 70]),
    "Years in current job": pd.cut(years_employed, [0, 1, 3, 5, 10, 20, 50]),
    "Loan as a multiple of income": pd.cut(credit_to_income, [0, 1, 2, 3, 4, 6, 10, 90]),
    "Average external score": pd.cut(external, [0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1]),
}
fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharey=True)
for ax, (title, group) in zip(axes.ravel(), groups.items()):
    rate = app.groupby(group, observed=True)["TARGET"].mean() * 100
    labels = [f"{band.left:g} to {band.right:g}" for band in rate.index]
    bars = ax.bar(labels, rate, color=BLUE)
    ax.bar_label(bars, fmt="%.1f", fontsize=9)
    ax.axhline(app["TARGET"].mean() * 100, color=GREY, ls="--", lw=1)
    ax.set_title(title)
    ax.set_ylabel("Default rate (%)")
plt.tight_layout()
plt.savefig("figures/who_defaults.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md("""
Older applicants and people settled in their job default less. Borrowing a lot against your income
barely matters, which surprised me. But the external scores are in a different league: the default rate falls from 28% to 2%.
The data dictionary calls them scores "from external data source" and says nothing about who makes them or how.
""")

code("""
print("default rate without a job date:", f"{app.loc[no_job_date, 'TARGET'].mean():.1%}")
print("default rate with one:          ", f"{app.loc[~no_job_date, 'TARGET'].mean():.1%}")
print("\\ndefault rate by occupation, lowest and highest:")
by_occupation = app.groupby("OCCUPATION_TYPE")["TARGET"].mean().sort_values()
print((pd.concat([by_occupation.head(3), by_occupation.tail(3)]) * 100).round(1).to_string())
""")

md("""
The gap was worth keeping: people with no job date default less, because most are pensioners with a steady income.

## From raw tables to 62 characteristics

The history tables have many rows per person, so I roll each one up to a single row. Here is one example, whether
people paid their instalments on time. The other five work the same way in `src/relational_features.py`.
""")

code("""
instalments = pd.read_csv("data/installments_payments.csv",
                          usecols=["SK_ID_CURR", "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT"], dtype="float32")
instalments["days_late"] = instalments["DAYS_ENTRY_PAYMENT"] - instalments["DAYS_INSTALMENT"]
print(f"{len(instalments):,} instalments, {(instalments['days_late'] > 0).mean():.1%} paid late")

lateness = instalments.groupby("SK_ID_CURR")["days_late"].agg(["mean", "max"])
lateness.head()
""")

code("""
from baseline_features import engineer_baseline
from relational_features import load_relational_features

history = load_relational_features(verbose=False)
matches = np.allclose(lateness["max"], history.set_index("SK_ID_CURR").loc[lateness.index, "INSTAL_DAYS_LATE_MAX"], equal_nan=True)
print("my example equals the project's version:", matches)

# engineer_baseline cleans the job date and adds ratios such as loan / income and repayment / income
features = engineer_baseline(app)
full = features.merge(history, on="SK_ID_CURR", how="left")
print(f"{len(full):,} applicants, {full.shape[1] - 3} characteristics to choose from")
""")

md("""
## A score to beat

I set aside 20% of the applicants. No model learns from them, I only use them to compare results. Then I try three simple
things: nothing at all, the external scores on their own, and an ordinary logistic regression on the application table, which
includes those scores.
""")

code("""
from baseline_model import build_pipeline
from fit_model import split_data

X_train, X_test, y_train, y_test = split_data(full)
print(f"{len(X_train):,} to learn from, {len(X_test):,} to test on ({y_test.mean():.2%} defaulted)")

external_only = -X_test["EXT_SOURCE_MEAN"].fillna(X_train["EXT_SOURCE_MEAN"].median())
simple_auc = roc_auc_score(y_test, external_only)

benchmark = build_pipeline().fit(X_train, y_train)
benchmark_pd = benchmark.predict_proba(X_test)[:, 1]
baseline_auc = roc_auc_score(y_test, benchmark_pd)

print("\\nAUC of approving everyone:           0.5000")
print(f"average external score only AUC:     {simple_auc:.4f}")
print(f"application-only benchmark AUC: {baseline_auc:.4f}")
""")

md("""
The average of the three external scores gets 0.716 with no model at all. Adding the rest of the application lifts that to
0.747. Most of the signal is already there before I build anything.

## Turning answers into points

A scorecard needs each answer grouped into ranges, with a number saying how safe each range is. The usual one is Weight of
Evidence (WoE): compare the range's share of all repayers with its share of all defaulters, and take the log. Above zero is
safer than average, below zero is riskier.
""")

code("""
bands = pd.qcut(X_train["EXT_SOURCE_MEAN"], 10).cat.add_categories("Missing").fillna("Missing")
table = pd.DataFrame({"band": bands, "defaulted": y_train}).groupby("band", observed=True)["defaulted"].agg(["count", "sum"])
repaid = table["count"] - table["sum"]
table["default rate"] = table["sum"] / table["count"]
table["WoE"] = np.log((repaid / repaid.sum()) / (table["sum"] / table["sum"].sum()))
table.round(3)
""")

code("""
fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(table.index.astype(str), table["WoE"], color=np.where(table["WoE"] < 0, RED, BLUE))
ax.axhline(0, color=GREY, lw=1)
ax.set_ylabel("Weight of Evidence")
ax.set_xlabel("Average external score")
ax.set_title("Low external scores are risky (red), high ones are safe (blue)")
plt.xticks(rotation=40, ha="right")
plt.tight_layout()
plt.savefig("figures/woe_ext_source_mean.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md("""
That one behaves. Many do not: with ten ranges the WoE jumps up and down as the value rises, which is hard to explain to a
customer and may only be noise. So I merge neighbouring ranges until the default rate moves in one direction only. Lenders call
this coarse classing.
""")

code("""
from woe_iv import fit_woe

column = "CREDIT_TERM"    # yearly repayment divided by the loan
before = fit_woe(X_train[column], y_train, n_bins=10)["table"]["woe"].drop("Missing")
after = fit_woe(X_train[column], y_train, n_bins=10, binning="monotone")["table"]["woe"].drop("Missing")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
for ax, woe, title in [(axes[0], before, "Ten equal ranges"), (axes[1], after, "After merging")]:
    ax.bar(range(len(woe)), woe, color=np.where(woe < 0, RED, BLUE))
    ax.set_xticks(range(len(woe)))
    ax.set_xticklabels(woe.index, rotation=40, ha="right", fontsize=8)
    ax.set_title(title)
axes[0].set_ylabel("Weight of Evidence")
fig.suptitle("Yearly repayment as a share of the loan")
plt.tight_layout()
plt.savefig("figures/coarse_classing.png", dpi=150, bbox_inches="tight")
plt.show()

challengers = json.load(open("outputs/challengers.json"))
print("AUC lost by merging, on a slice of the training data:", round(challengers["coarse_classing_auc_loss_validation"], 4))
holdout = challengers["holdout"]
print("AUC lost on the test applicants:              ", round(holdout["champion"]["auc"] - holdout["coarse_classing"]["auc"], 4))
""")

md("""
This is one of the worst cases, and merging has a price: the group on the far right really is safer, and now it loses points. Across
the whole model I measured a cost of 0.0029 of AUC on a slice of the training data. I had decided beforehand to accept up to 0.005,
so I kept the merged ranges. On the test applicants the cost turned out larger, 0.0046.

## Choosing 32 of the 62

Each characteristic has to pass three tests:

1. **Does it say anything?** Information value adds up how different repayers and defaulters are. Below 0.01, it goes.
2. **Is it a copy?** If two move together almost perfectly (correlation above 0.9), I keep the stronger.
3. **Does it point the right way?** Safer ranges must earn more points. If the fitted model reverses one, it goes and I refit.

The model itself is a logistic regression I wrote from scratch in `src/from_scratch_lr.py`, to be sure I understood it. This
cell runs the three tests and the fit, and takes about three minutes.
""")

code("""
from run_pipeline import build_validation_scores, summarise
from scorecard import reason_codes

result, scorecard, X_test, y_test, scores = build_validation_scores(full, verbose=False)
kept = result["kept_cols"]

print(f"start:                {result['n_candidate_features']}")
print(f"says something:       {result['n_after_iv_screen']}")
print(f"not a copy:           {result['n_after_correlation_gate']}")
print(f"points the right way: {len(kept)}")
print("\\nremoved in the last test:", ", ".join(name for name, _ in result["sign_gate_removed"]))
print(f"\\nmy regression against scikit-learn's: predictions correlate {result['pred_corr']:.6f}")
""")

md("""
Age is on the removed list. On its own it is a good signal, as the first chart showed. Next to years in a job and the
external scores it flips, and older people would have *lost* points. US rules forbid that for anyone aged 62 or over, so I am
glad the test caught it.

## Reading the scorecard

I scale the points so that 600 means 20 people repay for every 1 who defaults, and every 40 points doubles that. The table below is
what a loan officer would see for education.
""")

code("""
education = pd.DataFrame({
    "applicants": scorecard["woe_fits"]["NAME_EDUCATION_TYPE"]["table"]["n"],
    "points": scorecard["points_tables"]["NAME_EDUCATION_TYPE"].round(1)})
print(f"everyone starts with {scorecard['base_points']:.0f} points")
education.sort_values("points")
""")

code("""
spread = {}
for name in kept:
    column_points = scorecard["points_tables"][name]
    spread[name] = column_points.max() - column_points.min()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
pd.Series(spread).sort_values().tail(10).plot.barh(ax=axes[0], color=BLUE)
axes[0].set_title("What can move a score most")
axes[0].grid(False, axis="y")
axes[0].grid(True, axis="x")
axes[0].set_xlabel("Points between the worst and the best range")

points = scorecard["points_tables"]["EXT_SOURCE_3"]
axes[1].bar(points.index, points, color=np.where(points < 0, RED, BLUE))
axes[1].set_title("Points for the third external score")
axes[1].tick_params(axis="x", rotation=40)
plt.tight_layout()
plt.savefig("figures/points_by_bin.png", dpi=150, bbox_inches="tight")
plt.show()
""")

md("""
Two external scores matter most, then education. I have two worries about education. The 40 points for an academic degree come
from only 124 people, too few to trust. And education can stand in for things a lender must not use, which I have not tested.

## Does it work?

Now the 61,503 applicants I set aside.
""")

code("""
from metrics_scratch import bootstrap_auc_difference

summary = summarise(result, scorecard, X_test, y_test, scores)
low, high = summary["val_auc_ci95_bootstrap"]
print(f"AUC {summary['val_auc']:.4f} (between {low:.4f} and {high:.4f} in 95% of resamples), KS {summary['val_ks']:.4f}")
print(f"average score: repaid {summary['mean_score_repaid']:.0f}, defaulted {summary['mean_score_defaulted']:.0f}")

lift, lift_low, lift_high = bootstrap_auc_difference(
    y_test.to_numpy(), np.asarray(result["val_pred"]), np.asarray(benchmark_pd), n_boot=500, seed=42)
lightgbm_auc = challengers["holdout"]["lightgbm"]["auc"]
pd.DataFrame({"AUC": {
    "average external score": simple_auc,
    "logistic regression, application table": baseline_auc,
    "my scorecard": summary["val_auc"],
    "LightGBM (no points table)": lightgbm_auc}}).round(4)
""")

code("""
print(f"scorecard minus the simple regression: {lift:.4f}, between {lift_low:.4f} and {lift_high:.4f}")
""")

md("""
The scorecard beats the simple regression, but only by 0.007. LightGBM beats the scorecard by 0.027. So I would not sell this
scorecard on accuracy. What it offers is a reason for every decline, and points that anyone can check by hand.
""")

code("""
false_alarm, caught, _ = roc_curve(y_test, result["val_pred"])
order = scores.sort_values().index
defaulters_below = y_test.loc[order].cumsum() / y_test.sum()
repayers_below = (1 - y_test.loc[order]).cumsum() / (1 - y_test).sum()
widest = int(np.argmax(defaulters_below - repayers_below))
sorted_scores = scores.loc[order].to_numpy()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(false_alarm, caught, color=BLUE, lw=2, label=f"scorecard, AUC {summary['val_auc']:.3f}")
axes[0].plot([0, 1], [0, 1], color=GREY, ls="--", lw=1, label="coin toss, AUC 0.5")
axes[0].set(xlabel="Share of repayers below the cut-off", ylabel="Share of defaulters below the cut-off", title="ROC curve")
axes[0].legend()
axes[1].plot(sorted_scores, defaulters_below, color=RED, label="defaulted")
axes[1].plot(sorted_scores, repayers_below, color=BLUE, label="repaid")
axes[1].vlines(sorted_scores[widest], repayers_below.iloc[widest], defaulters_below.iloc[widest], color=GREY, ls="--",
               label=f"widest gap (KS) {summary['val_ks']:.3f}")
axes[1].set(xlabel="Score", ylabel="Share of applicants below the score", title="How far apart the two groups are")
axes[1].legend()
plt.tight_layout()
plt.savefig("figures/roc_and_ks.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"the gap is widest at {sorted_scores[widest]:.0f} points")
""")

md("""
Ranking is not enough. If the scorecard says 5% of a group will default, about 5% should.
""")

code("""
calibration = pd.DataFrame(summary["calibration_by_decile"])
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.plot([0, 28], [0, 28], color=GREY, ls="--", lw=1, label="perfect")
ax.plot(calibration["mean_predicted_pd"] * 100, calibration["observed_default_rate"] * 100, "o-", color=BLUE, label="scorecard")
ax.set(xlabel="Predicted default rate (%)", ylabel="Actual default rate (%)", title="Predicted against actual, ten equal groups")
ax.legend()
plt.tight_layout()
plt.savefig("figures/calibration.png", dpi=150, bbox_inches="tight")
plt.show()

near = summary["observed_odds_near_base_score"]
print(f"largest gap: {summary['calibration_max_abs_gap'] * 100:.1f} percentage points")
print(f"at around 600 points, {near['good_to_bad']:.1f} repaid for every 1 who defaulted (the design was 20)")
""")

md("""
## Did the messy history matter?

I left the odd rows of the history tables in. Now I take them out and rebuild everything: no bureau records updated after the
application, one currency only, negative debts and zero amounts marked as missing, and a debt total that stays missing when no
debt was reported.
""")

code("""
tidy = bureau[(bureau["DAYS_CREDIT_UPDATE"] <= 0) & (bureau["CREDIT_CURRENCY"] == "currency 1")].copy()
tidy.loc[tidy["AMT_CREDIT_SUM_DEBT"] < 0, "AMT_CREDIT_SUM_DEBT"] = np.nan
tidy["active"] = (tidy["CREDIT_ACTIVE"] == "Active").astype(int)

monthly = pd.read_csv("data/bureau_balance.csv", usecols=["SK_ID_BUREAU", "STATUS"], dtype={"STATUS": "category"})
monthly["late"] = monthly["STATUS"].isin(["1", "2", "3", "4", "5"]).astype("int8")
ever_late = monthly.groupby("SK_ID_BUREAU")["late"].max().rename("ever_late")
tidy = tidy.merge(ever_late, left_on="SK_ID_BUREAU", right_index=True, how="left")

by_person = tidy.groupby("SK_ID_CURR")
tidy_bureau = by_person.agg(
    BUREAU_COUNT=("SK_ID_BUREAU", "count"),
    BUREAU_ACTIVE_SHARE=("active", "mean"),
    BUREAU_DAYS_CREDIT_MIN=("DAYS_CREDIT", "min"),
    BUREAU_DAYS_CREDIT_MEAN=("DAYS_CREDIT", "mean"),
    BUREAU_OVERDUE_MAX=("CREDIT_DAY_OVERDUE", "max"),
    BUREAU_OVERDUE_MEAN=("CREDIT_DAY_OVERDUE", "mean"),
    BUREAU_CREDIT_SUM_TOTAL=("AMT_CREDIT_SUM", "sum"),
    BUREAU_EVER_DELINQUENT_SHARE=("ever_late", "mean"))
tidy_bureau["BUREAU_CREDIT_SUM_DEBT_TOTAL"] = by_person["AMT_CREDIT_SUM_DEBT"].sum(min_count=1)

tidy_previous = previous[~zero_amount].groupby("SK_ID_CURR").agg(
    PREV_AMT_APPLICATION_MEAN=("AMT_APPLICATION", "mean"), PREV_AMT_CREDIT_MEAN=("AMT_CREDIT", "mean"))
print(f"{len(bureau) - len(tidy):,} bureau records taken out, {zero_amount.sum():,} zero amounts treated as missing")
""")

code("""
replaced = list(tidy_bureau.columns) + list(tidy_previous.columns)
tidy_history = history.drop(columns=replaced).merge(tidy_bureau, on="SK_ID_CURR", how="left")
tidy_history = tidy_history.merge(tidy_previous, on="SK_ID_CURR", how="left")[history.columns]

tidy_result = build_validation_scores(features.merge(tidy_history, on="SK_ID_CURR", how="left"), verbose=False)[0]
print(f"AUC as published:      {result['val_auc']:.5f} with {len(kept)} characteristics")
print(f"AUC with tidy history: {tidy_result['val_auc']:.5f} with {len(tidy_result['kept_cols'])} characteristics")
print("same characteristics:", set(tidy_result["kept_cols"]) == set(kept))
""")

md("""
It makes no difference: the same 32 characteristics, and an AUC that moves only in the fifth decimal. I keep the published
model as it is.

## What would the lender gain?

I rank the test applicants by score and approve only the best. I assume the lender loses the same share (45%) of every loan that
defaults. That share changes the amounts, not the percentages below.
""")

code("""
from business_impact import lending_policy_table

policy = lending_policy_table(scores.to_numpy(), y_test.to_numpy(), X_test["AMT_CREDIT"].to_numpy())
view = policy[["approval_rate", "cut_off_score", "default_rate_approved", "loss_avoided_pct", "good_borrowers_declined_pct"]]
view.round(3)
""")

md("""
How much of that would the external scores have done by themselves?
""")

code("""
external_policy = lending_policy_table(external_only.mul(-1).to_numpy(), y_test.to_numpy(), X_test["AMT_CREDIT"].to_numpy())
for label, options in [("external scores only", external_policy), ("my scorecard", policy)]:
    top_80 = options[options["approval_rate"] == 0.8].iloc[0]
    print(f"{label:22s} avoids {top_80['loss_avoided_pct']:.1%} of losses, declines {top_80['good_borrowers_declined_pct']:.1%} of good customers")

turned_away = y_test[scores.rank(method="first") <= len(scores) - top_80["approved"]]
print(f"of the {len(turned_away):,} people my scorecard declines, {(turned_away == 0).mean():.0%} would have repaid")
""")

md("""
The external scores alone avoid 43.5%. My scorecard adds about three points to that. And most of the people it declines, 79%,
would have repaid. A low score means riskier than others, not a certain default.

Now one decline, with its reasons.
""")

code("""
declined = summary["example_declined_applicant"]
print(f"one applicant scored {declined['score']:.0f}, below the {declined['cut_off_score_at_80pct_approval']:.1f} needed at 80% approval")
all_reasons = reason_codes(X_test.loc[declined["holdout_row"]], scorecard, top_n=8)
for feature, points_lost in all_reasons:
    print(f"  lost {points_lost:.1f} points on {feature}")

# The same applicant's education, measured against higher education instead of an academic degree
education_points = scorecard["points_tables"]["NAME_EDUCATION_TYPE"]
own_education = X_test.loc[declined["holdout_row"], "NAME_EDUCATION_TYPE"]
print(f"education against higher education: {education_points['Higher education'] - education_points[own_education]:.1f} points")
""")

md("""
At 80% approval, the lender avoids 47% of its losses and turns away 17.2% of good customers. Whether that is a good trade depends on
what a good customer earns the lender, which this data does not say.

The customer would be given the top three reasons, and they come straight from the points. The biggest one is "your third external score is low", and
neither the lender nor the customer can see inside that score. The second is measured
against that tiny academic-degree group. Against higher education it would be 14.9 points
and fall out of the top three. Before real use I would merge the two groups.

## What I would tell the lender

Use the scorecard to rank applicants and explain declines, and start the discussion at the 80% cut-off. Before relying on it:

- **Test it on people you would normally refuse.** Every loan here had been approved, so the losses avoided are measured among
  approved customers only.
- **Test it on a later year.** The data has no dates, so my test applicants come from the same period as the training ones.
- **Ask how the external scores are made,** and whether they were drawn before the decision. Much of the accuracy rests on them.
- **Check education and occupation for hidden bias.** I removed sex and marital status, and age fell out, but other
  characteristics can stand in for them.
- **Do not use it for loan-loss provisions as it stands.** "Default" here is Home Credit's own payment-difficulty flag, not the
  90-days-late definition that bank rules use.
""")

code("""
published = json.load(open("outputs/results.json"))["metrics"]
published_policy = pd.DataFrame(json.load(open("outputs/business_impact.json"))["policies"])
for name in ["val_auc", "val_ks", "n_features_kept", "calibration_max_abs_gap", "mean_score_repaid", "mean_score_defaulted"]:
    assert np.isclose(summary[name], published[name]), name
assert np.allclose(policy["loss_avoided_pct"], published_policy["loss_avoided_pct"])

git_commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
changed = subprocess.run(["git", "status", "--porcelain", "--", "src", "tests", "build_notebook.py"],
                         capture_output=True, text=True).stdout.strip()
packages = {}
for package in ["numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "seaborn"]:
    packages[package] = version(package)

run_record = {
    "run_date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
    "runtime_minutes": round((time.time() - RUN_STARTED) / 60),
    "git_commit": git_commit,
    "uncommitted_code_changes": changed != "",
    "python": platform.python_version(),
    "packages": packages,
    "holdout_auc": float(summary["val_auc"]),
    "external_score_only_auc": float(simple_auc),
    "benchmark_auc": float(baseline_auc),
    "auc_lift_over_benchmark": float(lift),
    "auc_lift_ci95_paired_bootstrap": [float(lift_low), float(lift_high)],
    "external_score_only_loss_avoided_at_80pct": float(external_policy["loss_avoided_pct"].iloc[2]),
    "tidy_history_auc": float(tidy_result["val_auc"]),
    "characteristics_kept": len(kept),
}
with open("outputs/notebook_run.json", "w", encoding="utf-8") as f:
    json.dump(run_record, f, indent=2)
print("these figures match outputs/results.json; run recorded in outputs/notebook_run.json")
""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
with open("Credit_Risk_Scorecard.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"wrote Credit_Risk_Scorecard.ipynb with {len(cells)} cells")
