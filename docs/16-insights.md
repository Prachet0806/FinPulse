# 16 — Insights: why customers churn and what to try

Analysis of the bundled Telco churn dataset (7,043 customers, 26.5% churned). Reproduce with
`python scripts/run_churn_drivers.py`; the dashboard shows the same views on the 1,409-customer holdout.

**Read this as correlation, not cause.** Contract type, tenure and payment method overlap heavily. Where it
matters, a driver is also shown with contract type held constant. The data is a public proxy, so every
recommendation below is a hypothesis to test, not a measured result.

## Findings

| # | Finding | Holds with contract held constant? |
|---|---|---|
| 1 | **Month-to-month contracts carry most of the churn.** 55% of customers are month-to-month, but they make up 89% of churners (42.7% churn vs 11.3% on one-year and 2.8% on two-year contracts). | n/a |
| 2 | **The first six months are the riskiest.** Churn is 52.9% for customers in their first 6 months vs 9.5% after 4 years. | Only for month-to-month customers: 55.2% in the first 6 months vs 26.0% after 4 years. On one-year and two-year contracts, churn does not fall with tenure. |
| 3 | **Electronic-check payers churn far more.** 45.3% vs 15–19% for the other three payment methods. | Yes. Within month-to-month: 53.7% vs 32.6%. Within one-year: 18.4% vs 9.1%. |
| 4 | **Fibre-optic customers churn more than DSL or no-internet customers** (41.9% vs 19.0% and 7.4%). | Yes. Fibre vs DSL is 54.6% vs 32.2% on month-to-month and 19.3% vs 9.3% on one-year contracts. Fibre also costs more, so price may be part of it. |
| 5 | **Tech support's gap is mostly a contract effect.** Overall, 41.6% without vs 15.2% with. | Only partly. Among month-to-month internet customers: 50.4% vs 30.7%. Among one-year customers it nearly disappears: 14.7% vs 13.6%. |

## Segments (holdout)

Segment numbers can change every time the model is trained, so go by the description. These are from the
model run in [results](results.md).

| Segment | Profile | Share of customers | Observed churn | Predicted churn | Share of revenue at risk |
|---|---|---|---|---|---|
| Segment_1 | mid spend, mid tenure | 34% | 47.7% | 47.6% | 67% |
| Segment_2 | high spend, long tenure | 25% | 13.4% | 16.3% | 20% |
| Segment_3 | low spend, short tenure | 24% | 25.7% | 23.8% | 11% |
| Segment_0 | low spend, long tenure | 17% | 5.1% | 5.2% | 2% |

One segment holds a third of customers but two-thirds of expected monthly revenue at risk. Predicted churn is
close to observed churn in every segment.

## Who to contact

On the holdout (374 churners among 1,409 customers):

| Cut-off | Customers contacted | Churners caught | Contacts that reach a churner |
|---|---|---|---|
| Threshold 0.3 | 543 | 289 (77%) | 53% |
| Threshold 0.5 (model default) | 295 | 189 (51%) | 64% |
| Threshold 0.7 | 99 | 79 (21%) | 80% |
| Capacity of 300 contacts | 300 | 191 (51%) | 64% |

The choice depends on what a contact costs and how much a retained customer is worth. The dashboard's **Who to
contact** tab lets you set either a threshold or a team capacity. It ranks by churn risk only; the **Offers** tab
also weighs customer value and offer cost, so the two lists differ.

## What to try (hypotheses, each with a success metric)

1. **Contract conversion offer at months 2–5 for month-to-month customers.** Targets findings 1 and 2.
   *Measure:* share of month-to-month customers moving to a one-year plan, and 6-month churn in an offered
   group vs a hold-out group.
2. **Nudge electronic-check payers to automatic payment.** Finding 3 holds within every contract type, so it
   isn't just a contract effect. *Measure:* switch rate, then churn among switchers vs non-switchers.
3. **Bundle tech support only for new month-to-month internet customers.** Finding 5 says it's unlikely to
   help elsewhere. *Measure:* churn in the first 6 months with vs without the bundle.
4. **Prioritise the mid-spend, mid-tenure segment when capacity is limited.** *Measure:* revenue retained per contact compared with
   contacting by model score alone.

## Limits

- Cross-sectional public data with no dates, so no time-based validation and no observed treatment effects.
- Each group shown has at least 30 customers (50 in the script's ranking); some cross-tab cells are smaller
  and noisier.
- Monetary figures are scaled proxy values (see [Overview](01-overview.md)).
