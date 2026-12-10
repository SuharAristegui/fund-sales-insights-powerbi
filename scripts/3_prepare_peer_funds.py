"""Build the month-end price file of the real peer funds used on page 4.

Input : metricas_fondos.csv and nav_historico_long.csv, downloaded from
        Morningstar with the extraer_fondos.py script of my fund-portfolio-optimizer
        project.
Output: data/peer/peer_funds.csv and data/peer/peer_prices.csv. This folder is in
        .gitignore because the prices are not mine to redistribute.

Usage : python scripts/3_prepare_peer_funds.py "path/to/salida"
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

src = Path(sys.argv[1])
out = Path(__file__).resolve().parents[1] / "data" / "peer"
out.mkdir(parents=True, exist_ok=True)

meta = pd.read_csv(src / "metricas_fondos.csv")
nav = pd.read_csv(src / "nav_historico_long.csv", parse_dates=["fecha"])

asset_class = {"ALTERNATIVOS": "Alternatives", "MIXTO": "Multi-Asset"}
funds = pd.DataFrame({
    "ISIN": meta["ISIN"],
    "Peer Fund": meta["nombre_morningstar"].str.strip(),
    "Peer Asset Class": meta["Categoria"].map(
        lambda c: "Fixed Income" if c.startswith("RENTA FIJA") else
                  "Equity" if c.startswith("RENTA VARIABLE") else asset_class[c]),
})
prices = (nav.pivot_table(index="fecha", columns="isin", values="nav").resample("ME").last())
last_day = nav["fecha"].max()
if last_day < prices.index[-1]:                       # drop a month that has only just started
    prices = prices.iloc[:-1]
long = prices.rename_axis("Month End").melt(ignore_index=False, var_name="ISIN", value_name="NAV").dropna().reset_index()
long = long.sort_values(["ISIN", "Month End"])
long["Monthly Return"] = long.groupby("ISIN")["NAV"].pct_change()
long["Log Return"] = np.log1p(long["Monthly Return"])
gap = long.groupby("ISIN")["Month End"].diff().dt.days.max()
assert gap <= 31, "a fund has a missing month"
funds.to_csv(out / "peer_funds.csv", index=False, encoding="utf-8")
long.round({"NAV": 6, "Monthly Return": 6, "Log Return": 6}).to_csv(out / "peer_prices.csv", index=False, date_format="%Y-%m-%d")
print(len(funds), "funds,", len(long), "prices, last month", long["Month End"].max().date())
