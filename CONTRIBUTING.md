# Contributing to trustframe

Thanks for helping make data analysis more trustworthy. Every kind of contribution is welcome: bug reports, ideas,
documentation fixes, new checks and new examples.

## Questions, bugs and ideas

[Open an issue](https://github.com/santhoshchakilamcs/trustframe/issues/new/choose). The most useful reports include:

* the trustframe, pandas and Python versions (`python -c "import trustframe, pandas, sys; print(trustframe.__version__, pandas.__version__, sys.version)"`)
* a small DataFrame that reproduces the problem (a few rows built in code is ideal; please don't share private data)
* what you expected and what happened instead

A **false alarm** (a warning that shouldn't fire) or a **missed problem** (a real issue `scan` or `audit` didn't catch) is a
valuable report too.

## Setting up

```bash
git clone https://github.com/<your-username>/trustframe.git
cd trustframe
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]" pytest
pytest
```

Everything should pass (the DuckDB test is skipped if DuckDB isn't installed).

## Making a change

1. Fork the repository and create a branch: `git checkout -b fix-short-description`.
2. Make your change in `src/trustframe/`, and add or update a test in `tests/` that fails without it.
3. Run `pytest`.
4. Open a pull request that explains *what* changed and *why*. Link the issue if there is one.

CI runs the tests on Python 3.9, 3.11, 3.12 and 3.13 for every pull request.

## Guidelines

* **Dependencies:** the core needs only numpy and pandas. Anything else (Polars, DuckDB, matplotlib) must stay optional
  and be imported inside the function that uses it.
* **Python 3.9:** no `match` statements or `X | Y` type hints.
* **Plain language first:** every result's `summary()` should start with the verdict a busy reader needs, then the details.
  Prefer "75% of rows found no match" to "left_unmatched_ratio=0.75".
* **Honest numbers:** estimates come with intervals; assumptions are written out; checks prefer a clear warning over silent success.
* **Low false-alarm rate:** a new `scan` check should be tested on a clean dataset as well as a broken one.

## Releasing (maintainers)

1. Bump `version` in `pyproject.toml` and `__version__` in `src/trustframe/__init__.py`.
2. Push, then create a GitHub release tagged `v<version>`.
3. The `publish` workflow tests, builds and uploads to PyPI using trusted publishing.

## License

By contributing, you agree that your contributions are licensed under the [MIT License](LICENSE).
