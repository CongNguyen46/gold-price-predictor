# goldpred

A gold price forecasting package: compares naive, drift, linear, ridge and LightGBM models against honest baselines on daily gold futures data.

Not financial advice.

## Live dashboard

https://<user>.github.io/gold-price-predictor/

(Placeholder: replace `<user>` with the GitHub account that hosts the repo.)

## How it works

- Fetch daily gold futures prices.
- Build features from the price history.
- Run 5 models (naive, drift, linear, ridge, LightGBM) to forecast the next day.
- Append each forecast to a hash-chained log (`data/forecasts/forecasts.csv`).
- Score past forecasts against what actually happened (`data/forecasts/scores.csv`).
- Render a static site from the log and scores, published with GitHub Pages.

## Run it locally

```
uv sync
uv run goldpred train
uv run goldpred daily
```

The site is written to `site/index.html`.

## Tamper evidence

Each row in the forecast log contains the hash of the previous row, so editing or deleting an old row breaks the chain and is detectable. Branch protection on `main` (no force-push, no deletion) and weekly `record-YYYY-Www` tags add public, dated checkpoints of the log, and the commit history shows when each forecast was added.

These prove that the log was not quietly edited after the fact and that forecasts were published before their target dates. They do not prove the forecasts are any good; that is what the scores are for. They also do not stop someone with admin rights on the repo from rewriting history and re-hashing the whole chain. Such a rewrite would be visible, though, to anyone who cloned earlier or noted a tag or commit, because their copy would no longer match.

## Going live

1. Create a public GitHub repo named `gold-price-predictor`, add it as `origin` and push `main`.
2. Settings > Pages > Source: "GitHub Actions".
3. Settings > Branches: protect `main` against force-pushes and deletion, and allow `github-actions[bot]` to push.
4. Actions > "daily" > Run workflow.

Expected result: a green run, a `forecast: <date>` commit, and the dashboard live at the link above.
