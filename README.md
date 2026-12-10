# Fund Sales Insights (Power BI)

A Power BI report for the sales team of an asset manager. It answers four questions:

1. **Overview:** are we winning or losing client money, and where?
2. **Sales performance:** who is on target, and which funds are driving flows?
3. **Client retention:** which clients should we call first?
4. **Peer funds:** how do 26 real funds compare on risk and return?

![Overview](docs/preview_1_overview.png)
![Client retention](docs/preview_3_retention.png)

*The images are previews drawn in Python from the same data.*

**Data:** the sales data (clients, flows, AUM, targets, activity) is synthetic and describes a fictional asset manager. The fund prices on page 4 are real, come from Morningstar, and are not included in this repository.

## What the report shows

Data to 30 November 2026.

- **Money is leaving.** Net new money is EUR -190.7m this year, against a target of +426.3m and +455.7m in the same months of 2025.
- **Two regions are positive.** DACH brought in EUR 265.1m and Iberia 18.5m. France & Benelux lost 186.9m.
- **One fund explains much of the loss.** Market Neutral Equity lost EUR 163.8m.
- **Twelve clients are at high risk.** They hold EUR 448.5m, and ten of them have had no contact for two months or more.

## How it works

| Part | Tools | What it does |
|---|---|---|
| Data | Python | Generates four years of synthetic flows, AUM, targets and client activity |
| Risk score | scikit-learn | Estimates the probability that a client withdraws more than 15% of its AUM in the next three months |
| Data loading | Power Query (M) | Types the files, adds the risk score to each client, builds the calendar |
| Model | DAX | Star schema with 15 relationships, measures in folders, one row-level security role |
| Report | Power BI project (PBIP) | Four pages, saved as text files so changes can be reviewed in Git |

### Model design

- **Star schema:** `Flows`, `AUM`, `Targets` and `Activity` are fact tables; `Date`, `Fund`, `Client` and `Sales Rep` are shared dimensions.
- **AUM is never summed over time.** `[AUM]` takes the last month end in the selected period.
- **Like-for-like years.** With data to November, last year's figure also stops in November.
- **Targets are set per sales rep.** They cannot be split by fund or client type, so the report does not show them there.
- **Row-level security:** the `DACH sales team` role only sees its own region.

### Risk score

Logistic regression on months since last contact, recent contacts, recent flows, recent returns, number of funds and AUM. It is trained on months up to June 2025 and tested on October 2025 to August 2026.

| Test result | Value |
|---|---|
| Share of client-months followed by a large redemption | 13.8% |
| Same share in the 10% with the highest score | 27.3% |
| ROC AUC | 0.63 |

Calling the highest-scored 10% finds about twice as many real cases as calling at random. The model is useful for ordering calls, not for predicting any single client.

## How to open it

1. Install [Power BI Desktop](https://www.microsoft.com/power-platform/products/power-bi/desktop) (free, Windows, September 2026 version or later).
2. Open `FundSalesInsights.pbip`.
3. Go to **Transform data > Edit parameters** and set `DataFolder` to the full path of the `data` folder.
4. Select **Refresh**.

Without the Morningstar prices, page 4 is empty and the other pages work. To rebuild the data:

```bash
pip install -r requirements.txt
python scripts/1_generate_sales_data.py
python scripts/2_score_redemption_risk.py
python scripts/3_prepare_peer_funds.py "path/to/salida"   # optional, needs your own price download
```

## Limitations

- The client behaviour is simulated, with a built-in link between contact, returns and redemptions. The risk model partly recovers that link, so its results say nothing about real clients.
- Peer fund figures use month-end prices, so drawdowns inside a month are not visible. The funds all exist today, which leaves out those that closed.

## Author

Suhar Aristegui, Artificial Intelligence student at EHU/UPV.
