"""Generate the synthetic distribution data of a fictional asset manager.

Nothing here describes a real company, client or sales person. Fund returns,
client flows, sales activity and targets are simulated with a fixed seed.

Output (data/): funds, clients, sales_reps, flows, aum, activity, targets.
Run from the project folder:  python scripts/1_generate_sales_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(2027)

START, END = "2022-12-31", "2026-11-30"          # first row = opening position
MONTHS = pd.date_range(START, END, freq="ME")
N_CLIENTS = 120

# ------------------------------------------------------------------ dimensions
# name, asset class, management fee (% p.a.), yearly return, yearly volatility
FUNDS = [
    ("Global Equity Core",        "Equity",       0.75, 0.095, 0.130),
    ("Global Equity Quality",     "Equity",       0.85, 0.105, 0.125),
    ("European Small Cap",        "Equity",       0.95, 0.070, 0.165),
    ("Emerging Markets Equity",   "Equity",       0.95, 0.060, 0.180),
    ("Global Technology",         "Equity",       0.90, 0.150, 0.210),
    ("Euro Short Duration Bond",  "Fixed Income", 0.25, 0.032, 0.015),
    ("Euro Aggregate Bond",       "Fixed Income", 0.35, 0.028, 0.045),
    ("Global High Yield",         "Fixed Income", 0.60, 0.060, 0.070),
    ("Balanced Income",           "Multi-Asset",  0.65, 0.052, 0.070),
    ("Dynamic Allocation",        "Multi-Asset",  0.75, 0.060, 0.090),
    ("Market Neutral Equity",     "Alternatives", 1.00, 0.045, 0.045),
    ("Euro Money Market",         "Money Market", 0.10, 0.027, 0.002),
]
funds = pd.DataFrame(FUNDS, columns=["Fund", "Asset Class", "Management Fee", "mu", "vol"])
funds.insert(0, "FundKey", range(1, len(funds) + 1))
funds["Management Fee"] /= 100

REGIONS = {"DACH": ["Switzerland", "Germany", "Austria"], "Iberia": ["Spain", "Portugal"],
           "Nordics": ["Sweden", "Denmark", "Norway"], "CEE": ["Poland", "Czechia", "Slovakia"],
           "France & Benelux": ["France", "Netherlands", "Luxembourg"]}
REP_COUNT = {"DACH": 3, "Iberia": 2, "Nordics": 2, "CEE": 1, "France & Benelux": 2}
reps = pd.DataFrame([(f"{r} Rep {i + 1}", r) for r, n in REP_COUNT.items() for i in range(n)],
                    columns=["Sales Rep", "Region"])
reps.insert(0, "SalesRepKey", range(1, len(reps) + 1))

TYPES = {"Private Bank": (0.30, 70), "Fund of Funds": (0.18, 55), "Insurance": (0.14, 110),
         "Pension Fund": (0.12, 130), "Digital Platform": (0.12, 45), "Family Office": (0.14, 22)}
client_rows = []
for k in range(1, N_CLIENTS + 1):
    ctype = rng.choice(list(TYPES), p=[v[0] for v in TYPES.values()])
    rep = reps.iloc[rng.choice(len(reps), p=[.12, .12, .11, .10, .10, .08, .08, .09, .10, .10])]
    client_rows.append((k, f"{ctype} {k:03d}", ctype, rng.choice(REGIONS[rep.Region]), rep.SalesRepKey))
clients = pd.DataFrame(client_rows, columns=["ClientKey", "Client", "Client Type", "Country", "SalesRepKey"])

# ------------------------------------------------------------ fund returns
T, F = len(MONTHS), len(funds)
market = rng.normal(0, 1, T)
load = funds["Asset Class"].map({"Equity": .85, "Multi-Asset": .85, "Fixed Income": .35,
                                 "Alternatives": .2, "Money Market": 0}).to_numpy()
z = market[:, None] * load + rng.normal(0, 1, (T, F)) * np.sqrt(1 - load ** 2)
ret = funds["mu"].to_numpy() / 12 + z * funds["vol"].to_numpy() / np.sqrt(12)
ret[0] = 0
momentum = pd.DataFrame(ret).rolling(6, min_periods=1).sum().to_numpy()
peer_gap = momentum - (funds["mu"].to_numpy() / 2)          # 6m return vs expected

# ------------------------------------------------------------ client behaviour
rep_skill = dict(zip(reps.SalesRepKey, rng.normal(0, 0.25, len(reps))))
aum_rows, flow_rows, act_rows = [], [], []
for c in clients.itertuples():
    n_f = rng.integers(2, 6)
    held = rng.choice(F, n_f, replace=False)
    size = TYPES[c._3][1] * rng.lognormal(-0.25, 0.7) * 1e6
    aum = np.zeros(F)
    aum[held] = size * rng.dirichlet(np.ones(n_f) * 2)
    contact_rate = np.clip(rng.gamma(4, 0.22), 0.1, 2.5)
    gap, stress = 0, 0.0
    for t, m in enumerate(MONTHS):
        if t:
            # sales activity: some clients go quiet for a while
            if rng.random() < 0.03:
                contact_rate = np.clip(rng.gamma(4, 0.22), 0.05, 2.5)
            contacts = rng.poisson(contact_rate)
            gap = 0 if contacts else gap + 1
            for _ in range(contacts):
                day = rng.integers(1, m.day + 1)
                act_rows.append((m.replace(day=int(day)), c.ClientKey, c.SalesRepKey,
                                 rng.choice(["Call", "Meeting", "Webinar"], p=[.55, .30, .15])))
            aum = aum * (1 + ret[t])
            total = aum.sum()
            if total > 0:
                perf = float((aum / total) @ peer_gap[t])
                logit = -4.1 + 0.42 * min(gap, 6) - 9.0 * perf + 0.9 * stress - 1.2 * rep_skill[c.SalesRepKey]
                big_exit = rng.random() < 1 / (1 + np.exp(-logit))
                stress = 1.0 if big_exit else stress * 0.6
                for f in np.flatnonzero(aum > 0):
                    inflow = outflow = 0.0
                    if rng.random() < 0.40:
                        season = 1.25 if m.month in (1, 2, 3) else 0.65 if m.month in (7, 8) else 1.0
                        inflow = aum[f] * rng.gamma(2, 0.022) * season * (1 + rep_skill[c.SalesRepKey]) \
                            * np.exp(4 * peer_gap[t, f]) * (0.5 if gap > 3 else 1)
                    if rng.random() < 0.28:
                        outflow = aum[f] * rng.gamma(2, 0.016)
                    if big_exit:
                        outflow += aum[f] * rng.uniform(0.12, 0.55)
                    inflow, outflow = round(inflow, -3), round(min(outflow, aum[f]), -3)
                    for amount, kind in ((inflow, "Subscription"), (-outflow, "Redemption")):
                        if amount:
                            day = pd.offsets.BDay().rollback(m.replace(day=int(rng.integers(5, m.day + 1))))
                            flow_rows.append((day, c.ClientKey, c.SalesRepKey, f + 1, kind, amount))
                    aum[f] = max(aum[f] + inflow - outflow, 0)
                # cross-selling: a happy client buys a new fund
                free = np.flatnonzero(aum == 0)
                if len(free) and rng.random() < 0.012 * (1 + rep_skill[c.SalesRepKey]):
                    f = rng.choice(free)
                    amount = round(total * rng.uniform(0.04, 0.12), -3)
                    aum[f] += amount
                    flow_rows.append((m.replace(day=15), c.ClientKey, c.SalesRepKey, f + 1, "Subscription", amount))
        for f in np.flatnonzero(aum > 0):
            aum_rows.append((m, c.ClientKey, c.SalesRepKey, f + 1, round(aum[f], 2)))

aum = pd.DataFrame(aum_rows, columns=["Month End", "ClientKey", "SalesRepKey", "FundKey", "AUM EUR"])
flows = pd.DataFrame(flow_rows, columns=["Date", "ClientKey", "SalesRepKey", "FundKey", "Flow Type", "Amount EUR"])
activity = pd.DataFrame(act_rows, columns=["Date", "ClientKey", "SalesRepKey", "Activity Type"])

# ------------------------------------------------------------ targets
# Net new money target per rep and month: 4.5% of the opening AUM of the year, shaped by season
rows = []
shape = {1: 1.3, 2: 1.3, 3: 1.3, 7: .7, 8: .6}
for y in range(2023, 2027):
    base = aum[aum["Month End"] == f"{y - 1}-12-31"].groupby("SalesRepKey")["AUM EUR"].sum()
    w = np.array([shape.get(i, 1.0) for i in range(1, 13)]); w /= w.sum()
    for rep, v in base.items():
        for i in range(12):
            rows.append((pd.Timestamp(y, i + 1, 1), rep, round(v * 0.045 * w[i], -3)))
targets = pd.DataFrame(rows, columns=["Month Start", "SalesRepKey", "Target EUR"])

for name, df in {"funds": funds.drop(columns=["mu", "vol"]), "clients": clients, "sales_reps": reps,
                 "flows": flows.sort_values("Date"), "aum": aum, "activity": activity.sort_values("Date"),
                 "targets": targets}.items():
    df.to_csv(OUT / f"{name}.csv", index=False, date_format="%Y-%m-%d", encoding="utf-8")
    print(f"{name:<11}{len(df):>7,} rows")
