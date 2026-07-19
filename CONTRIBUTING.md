# Contributing

This started as an academic project and is maintained as a portfolio piece, but contributions, bug reports, and suggestions are welcome — especially around methodology review, since that's the whole point of this repo.

## How to contribute

1. Fork the repository.
2. Create a feature branch: `git checkout -b feature/your-improvement`.
3. Make your changes. If you touch `src/preprocessing.py` or `src/modeling.py`, please make sure any new transformation is fit **only on the training split** — this repo exists partly to demonstrate that discipline, so PRs that reintroduce leakage will be asked to fix it before merge.
4. Add or update tests in `tests/` if you change pipeline behavior.
5. Run the test suite: `pytest tests/`.
6. Commit with a clear message and open a Pull Request describing the change and why it matters.

## Reporting issues

If you spot a methodological problem (data leakage, an inappropriate metric, a misleading plot), please open an issue — that kind of feedback is the most valuable kind for this project.

## Code style

- Follow PEP 8.
- Prefer explicit, documented functions over inline scripting.
- Every function that fits a transformer/model should make it obvious in its docstring whether it's safe to call on data that includes the test set.
