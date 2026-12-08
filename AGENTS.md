# Agent testing rules

Every test added to this repository must be collected and run in CI on pull
requests and on `main`. Never create a test that is excluded from CI. Keep
expensive tests short enough for the CI time budget while retaining a meaningful
assertion. Run the applicable local checks before proposing a change; if the
required hardware is unavailable, report which checks could not run locally.
