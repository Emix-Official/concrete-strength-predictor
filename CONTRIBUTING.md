# Team Workflow (read this first)

1. Clone the repo and install deps: `pip install -r requirements.txt`
2. Never push to `main`. Make your own branch:
   `git checkout -b <member-no>-<task>`  e.g. `git checkout -b m3-cleaning`
3. Only edit YOUR notebook / files (see ownership table in README.md).
4. Commit and push your branch:
   `git add . && git commit -m "what you did" && git push -u origin <branch>`
5. Open a Pull Request on GitHub and tag Member 1 to review and merge.
6. Before starting new work: `git checkout main && git pull`

## File handoffs
| From | To | File |
|---|---|---|
| M2 | M3 | `data/concrete_raw.csv` |
| M3 | M4, M5 | `data/concrete_clean.csv` |
| M5 | M6, M7 | `data/train.csv`, `data/test.csv` (scaled or unscaled, say which in the PR) |
| M8 | M1 | `models/best_model.joblib` (a full sklearn Pipeline: scaler + model) |

## Rules
- Column names: `Cement, Slag, FlyAsh, Water, Superplasticizer, CoarseAggregate, FineAggregate, Age, Strength`
- Target column: `Strength` (MPa)
- Use `random_state=42` everywhere.
- Clear notebook outputs of huge plots before committing if the file gets heavy.
