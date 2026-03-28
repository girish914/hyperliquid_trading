# Paper Trading Guide

This is the validation layer that sits between research and real money.

## What It Does

The paper trader watches multiple shortlisted candidates in parallel and does not
place any real orders.

On each run it:

1. downloads the latest candles for each coin and interval
2. settles the previous paper position using the newly closed candle
3. retrains the model on the rolling training window
4. generates the next signal using the latest closed candle
5. updates a dashboard and decision journal

## Why This Helps

A 4h strategy does not trade often, so waiting for one live trade at a time is
slow. This paper trader speeds up validation by:

- tracking several candidates at once
- backfilling recent candles on startup
- producing immediate logs and dashboards
- making sure live signal generation matches research logic

## Candidate Sets

Main long-focused candidates live in `hyperliquid_v2/paper_candidates.json`.

Short-focused candidates now live in `hyperliquid_v2/paper_candidates_short.json`.
These came from the dedicated short sweep documented in `hyperliquid_v2/SHORT_CANDIDATES.md`.

## Outputs

Running the paper trader creates a session folder under `hyperliquid_v2/paper_output/`.

Important files:

- `state.json`: persistent runtime state for each candidate
- `candidate_states.csv`: current snapshot table
- `decision_journal.csv`: every bootstrap and rebalance event
- `dashboard.md`: quick text dashboard
- `dashboard.html`: browser-friendly dashboard
- `paper_config_snapshot.json`: exact config used for the session

## Commands

Single paper cycle for the main long candidates:

```bash
python -m hyperliquid_v2 --paper-config hyperliquid_v2/paper_candidates.json
```

Single paper cycle for the short candidates:

```bash
python -m hyperliquid_v2 --paper-config hyperliquid_v2/paper_candidates_short.json
```

Continuous paper trading loop:

```bash
python -m hyperliquid_v2 --paper-config hyperliquid_v2/paper_candidates_short.json --paper-loop
```

Run a short validation loop with a custom poll interval:

```bash
python -m hyperliquid_v2 --paper-config hyperliquid_v2/paper_candidates_short.json --paper-iterations 3 --paper-sleep-seconds 10
```

Print the latest terminal snapshot from the current paper session:

```bash
python -m hyperliquid_v2 --paper-config hyperliquid_v2/paper_candidates_short.json --paper-status
```

Watch the paper session live in the terminal:

```bash
python -m hyperliquid_v2 --paper-config hyperliquid_v2/paper_candidates_short.json --paper-tail
```

Watch the paper session with faster refreshes:

```bash
python -m hyperliquid_v2 --paper-config hyperliquid_v2/paper_candidates_short.json --paper-tail --paper-tail-seconds 5
```

Inspect an already-created session folder directly:

```bash
python -m hyperliquid_v2 --paper-session-dir hyperliquid_v2/paper_output/top_short_4h_candidates --paper-status
```

## Background Automation On Windows

Start the short paper trader in the background:

```powershell
powershell -ExecutionPolicy Bypass -File hyperliquid_v2\scripts\start_background_paper.ps1
```

Show whether the background runner is alive and tail its log files:

```powershell
powershell -ExecutionPolicy Bypass -File hyperliquid_v2\scripts\show_background_paper.ps1
```

Stop the background runner:

```powershell
powershell -ExecutionPolicy Bypass -File hyperliquid_v2\scripts\stop_background_paper.ps1
```

The background launcher defaults to `hyperliquid_v2/paper_candidates_short.json`,
so it is ready for the short-validation lane out of the box.

## How To Read The Dashboard

- `paper_return`: return since the paper session started
- `benchmark_return`: simple buy-and-hold return over the same paper session
- `alpha_vs_benchmark`: how far ahead or behind the candidate is versus buy-and-hold
- `active_ratio`: how often the candidate was actually in the market
- `trade_count`: number of position changes in the paper session
- `max_drawdown`: worst peak-to-trough decline in the paper session

## How To Read The Terminal Monitor

- `Open positions`: how many candidates are currently in a trade right now
- `Total position changes`: how many paper entries and exits have happened so far
- `Positive candidates`: how many candidates are currently above zero paper return
- `Recent journal rows`: the latest rebalances, including position changes and costs

A simple workflow is to keep two terminals open:

1. run the paper trader with `--paper-loop`
2. run the monitor with `--paper-tail`

Or, on Windows, run the background launcher and check it with the status script.

## What Counts As Success

A candidate is worth deeper validation if:

- it stays profitable after costs
- it does not collapse in drawdown
- it behaves similarly to what the research suggested
- it is not relying on only one or two lucky trades

If a candidate looks unstable in paper trading, we reject it before any real money is involved.
