"""Score each client's probability of a large redemption in the next 3 months.

Target   : net redemptions over the next 3 months above 15% of current AUM.
Split    : by time, not at random. Train on months up to Jun 2025, test on
           Oct 2025 - Aug 2026. The gap keeps training labels (which look three
           months ahead) from overlapping with the test period.
Output   : data/client_risk.csv (one row per client) and docs/model_metrics.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
HORIZON, THRESHOLD = 3, 0.15

aum = pd.read_csv(DATA / "aum.csv", parse_dates=["Month End"])
flows = pd.read_csv(DATA / "flows.csv", parse_dates=["Date"])
activity = pd.read_csv(DATA / "activity.csv", parse_dates=["Date"])
me = pd.offsets.MonthEnd(0)

# ---------------------------------------------------------- client x month panel
A = aum.pivot_table(index="Month End", columns="ClientKey", values="AUM EUR", aggfunc="sum").fillna(0)
NET = (flows.assign(m=flows["Date"] + me).pivot_table(index="m", columns="ClientKey", values="Amount EUR",
       aggfunc="sum").reindex(index=A.index, columns=A.columns).fillna(0))
ACT = (activity.assign(m=activity["Date"] + me).groupby(["m", "ClientKey"]).size().unstack()
       .reindex(index=A.index, columns=A.columns).fillna(0))
N_FUNDS = (aum.groupby(["Month End", "ClientKey"]).size().unstack()
           .reindex(index=A.index, columns=A.columns).fillna(0))

prev = A.shift(1)
market = ((A - NET) / prev - 1).where(prev > 0)                # return excluding flows
silent = pd.DataFrame(0, index=A.index, columns=A.columns, dtype=float)
for i in range(1, len(A)):                                     # months since last contact
    silent.iloc[i] = np.where(ACT.iloc[i] > 0, 0, silent.iloc[i - 1] + 1)

features = {
    "Months since contact": silent,
    "Contacts last 6m": ACT.rolling(6).sum(),
    "Net flow last 3m %": NET.rolling(3).sum() / A.shift(3).replace(0, np.nan),
    "Return last 6m": market.rolling(6).sum(),
    "Funds held": N_FUNDS,
    "Log AUM": np.log(A.replace(0, np.nan)),
}
panel = pd.concat({k: v.stack() for k, v in features.items()}, axis=1)
future = sum(NET.shift(-k) for k in range(1, HORIZON + 1))
panel["y"] = ((future / A.replace(0, np.nan)) < -THRESHOLD).astype(float).where(future.notna()).stack()
panel.index.names = ["m", "ClientKey"]
X_cols = list(features)

full = panel.dropna(subset=X_cols)
lab = full.dropna(subset=["y"])
m = lab.index.get_level_values("m")
train, test = lab[m <= "2025-06-30"], lab[m >= "2025-10-31"]

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(train[X_cols], train["y"])
p = model.predict_proba(test[X_cols])[:, 1]
top = p >= np.quantile(p, 0.90)
metrics = {
    "train_rows": len(train), "test_rows": len(test),
    "test_base_rate": round(test["y"].mean(), 3),
    "test_roc_auc": round(roc_auc_score(test["y"], p), 3),
    "test_average_precision": round(average_precision_score(test["y"], p), 3),
    "precision_top_10pct": round(test["y"][top].mean(), 3),
    "mean_predicted_probability": round(p.mean(), 3),
    "coefficients_standardised": dict(zip(X_cols, model[-1].coef_[0].round(3).tolist())),
}
print(json.dumps(metrics, indent=2))
(ROOT / "docs").mkdir(exist_ok=True)
(ROOT / "docs" / "model_metrics.json").write_text(json.dumps(metrics, indent=2))

# ---------------------------------------------------------- score today's book
model.fit(lab[X_cols], lab["y"])                               # refit on all labelled months
now = full.xs(A.index.max(), level="m").copy()
now["Redemption Risk"] = model.predict_proba(now[X_cols])[:, 1].round(4)
# Bands are set by how many clients the team can call, not by a magic probability
rank = now["Redemption Risk"].rank(ascending=False, method="first")
n = len(now)
now["Risk Band"] = np.select([rank <= n * .10, rank <= n * .30], ["High", "Medium"], "Low")
out = now.reset_index()[["ClientKey", "Redemption Risk", "Risk Band", "Months since contact",
                         "Net flow last 3m %", "Return last 6m"]]
out = out.rename(columns={"Months since contact": "Months Since Contact",
                          "Net flow last 3m %": "Net Flow 3M Pct", "Return last 6m": "Return 6M"})
out["Months Since Contact"] = out["Months Since Contact"].astype(int)
out.round(4).to_csv(DATA / "client_risk.csv", index=False)
print(out["Risk Band"].value_counts().to_string())
