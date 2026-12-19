# Going live

This is the historical one-time launch checklist for publishing the repo and starting the forecast log. Statements such as "the log starts empty" and "`data/forecasts/` holds only a `.gitkeep`" describe the pre-launch state, not the repo today.

The forecast log is permanent once published, so the order matters. Every log row records the `git_sha` of the code that made it, and the log starts empty (`data/forecasts/` holds only a `.gitkeep`) so that no row points at a commit that is later rewritten.

1. Fix the commit author email/history (this rewrites every commit SHA, so it must happen before anything records a SHA that matters).
2. Retrain from the new HEAD (`uv run goldpred train`) and commit `models/`, so each `meta.json` carries a real, clean `git_sha`.
3. Create a public GitHub repo named `gold-price-predictor`, add it as `origin`, and push `main`. In Settings > Pages, set Source to "GitHub Actions".
4. Run Actions > "daily" > Run workflow by hand. This first Actions run writes the genesis rows of the log with the real `GITHUB_SHA`.
5. Protect `main`: Settings > Rules > Rulesets > New branch ruleset, target the default branch, empty bypass list, and turn on only "Restrict deletions" and "Block force pushes". Don't require pull requests or status checks: the daily job pushes straight to `main`, and these two rules don't block a normal push. Optionally add a tag ruleset for `record-*` with "Restrict updates" and "Restrict deletions" (leave "Restrict creations" off so the job can create tags).

Expected result: a green run, a `forecast: <date>` commit, and the dashboard live at https://congnguyen46.github.io/gold-price-predictor/.

Outside CI, `git_sha` gets a `-dirty` suffix when the working tree has uncommitted or untracked changes.
