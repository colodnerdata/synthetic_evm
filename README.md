# Synthetic EVM Generator

Synthetic **PV, EV and AC** data for earned value management (EVM) analysis, teaching and tooling, in the native shape of a contractor's EVM submission: a dotted WBS tree reported at every level, each month, with current-period and cumulative values, plus the baseline schedule's activities and dependencies. Each run simulates a portfolio of $100M, 60-month projects, one or more per configured scenario. How the work was actually executed (time warps, cost factors, rework) stays **latent**: the output contains only what a program office would actually receive.

The generator is seeded and deterministic: the same seed and settings reproduce every number.

## Getting started

Everything runs through [uv](https://docs.astral.sh/uv/), which installs Python 3.13 (see `.python-version`; 3.12 and later work) and the dependencies pinned in `uv.lock` (`numpy`, `pandas`).

```bash
uv sync
uv run python generate_evm.py --seed 12345 --out output
```

The runner prints the project count and the range of dynamic reporting horizons, then writes `projects.csv`, `wbs.csv`, `reports.csv`, `activities.csv` and `dependencies.csv` to `--out`.

| Option | Default | Meaning |
|---|---|---|
| `--seed` | `20260922` | Master random seed. Change it for a new portfolio with the same statistical assumptions. |
| `--out` | `synthetic_evm_output` | Output directory (created if missing). |
| `--scenarios` | all | Space-separated scenario names, e.g. `--scenarios nominal combined_overrun`. |
| `--projects-per-scenario` | `1` | Independent projects drawn from each scenario. Raising it adds projects after the existing ones and changes none of them. |
| `--settings` | none | TOML file of engine settings to override; see [Settings files](#settings-files). |

`synthetic_evm_output/` is a committed sample generated with the default seed (`uv run python generate_evm.py`), so you can inspect the shape of the data without running anything. Generated CSVs elsewhere are gitignored.

### Choose a starting point

| If you want to… | Start here |
|---|---|
| Get a dataset | Run `generate_evm.py` (above) or open the committed sample in `synthetic_evm_output/`. |
| Explore the sample in Excel | Open `synthetic_evm_output/monthly.xlsx` — see [The pivot demo](#the-pivot-demo). |
| Chart each run in Excel | Build on `synthetic_evm_output/monthly_charts.xlsx` — see [The charts workbook](#the-charts-workbook). |
| Use it from code | See [Use from Python](#use-from-python). |
| Run or extend the tests | See [Development](#development) and [docs/TESTING.md](docs/TESTING.md). |
| Change what the portfolio looks like | Edit `synthetic_evm/config.py` — see [Tuning the assumptions](#tuning-the-assumptions). |
| Understand how the numbers are produced | Read [How the simulation works](#how-the-simulation-works), then `synthetic_evm/engine.py`. |
| See the EVM concepts as charts | Open `EVM Concepts Graphs.xlsx` — see [The concepts workbook](#the-concepts-workbook). |

## Public output

Five tables, schema version `0.2.0` (stored in `projects.schema_version`). Money is in currency units with two decimals. No EVM metrics (CPI, SPI, EAC…) are stored; compute those from the raw values.

### `projects`

One row per project.

| Column | Meaning |
|---|---|
| `project_id` | `P001`, `P002`, … in scenario order, then the second project of each scenario, and so on. |
| `scenario` | Scenario name from `config.SCENARIOS`. |
| `seed` | The master seed of the run. |
| `wbs_partition` | How BAC was split across WBS elements: `balanced`, `moderate`, `concentrated` or `dominant_wbs`. Cycled by project so a default run shows all four. |
| `BAC` | Budget at completion for the project. |
| `planned_duration_months` | Length of the baseline (PMB). |
| `start_date` | A date in the month of period 1 (`generate_portfolio(start_date=...)`, default `2025-10-01`). |
| `schema_version` | Version of this table layout. |

### `wbs`

One row per WBS element at every level: `project_id`, `wbs_id`, `parent_wbs_id`, `level`, `is_leaf`, `BAC`.

The tree is in the id: `1` is the project, `1.2` is a child of `1`, and `1.2.3` is a child of `1.2`. Today every project has three levels: the root, two to four level-2 groups (`WbsTreeSettings.group_count_range`), and the simulated elements as leaves. `parent_wbs_id`, `level` and `is_leaf` spell the tree out so a consumer need not parse ids. A parent's BAC is the sum of its children's, and the root's equals the project BAC, to the cent. Keep `wbs_id` and `parent_wbs_id` as text.

### `reports`

One row per WBS element (every level) and monthly period: `project_id`, `wbs_id`, `period` (1-based), `period_end` (the last day of the month), then `PV_cur`, `EV_cur`, `AC_cur` (this period) and `PV_cum`, `EV_cum`, `AC_cum` (to date).

Only the leaf elements are simulated. A parent's values are the sum of its children's, and each cumulative value is the running sum of the current-period values, both exact to the cent. `leaf_periods(data)` returns the leaf rows as a long table of incremental `PV`, `EV`, `AC`, which is what most models consume.

### `activities`

The baseline schedule, one row per activity: `project_id`, `activity_id` (`A0001`, … within a project), `wbs_id` (always a leaf), `planned_start_period`, `planned_finish_period` (inclusive, within the baseline) and `evt` (the earned-value technique). Actual start and finish are not published: progress shows only through EV.

### `dependencies`

Baseline logic between activities: `project_id`, `predecessor_id`, `successor_id`, `relationship` and `lag_periods`. The engine produces finish-to-start (`FS`) links with zero lag. By default both activities sit on the same leaf element; when `logic.cross_wbs_link_probability` is above zero, a link may also join activities on different leaf elements of the same project.

### Opening the CSVs in Excel

Excel treats `wbs_id` as a number when it opens a CSV directly, so `1.10` becomes `1.1` and saving writes that back. Load the files with *Data → From Text/CSV* (or Power Query) and set `wbs_id` and `parent_wbs_id` to **Text**.

### Invariants

`validate_portfolio` runs at the end of every `generate_portfolio` call and raises `AssertionError` if any of these break.

Structural rules, which any native-format data should meet:

- keys are unique (`project_id`; `project_id`+`wbs_id`; `project_id`+`wbs_id`+`period`; `project_id`+`activity_id`);
- each project has one root, every element's parent exists, and `parent_wbs_id`, `level` and `is_leaf` agree with the dotted id;
- parent BAC and every parent's period values equal the sum of their children's, root BAC equals project BAC, and cumulative values are running sums, to the cent;
- every element has one row for every period from 1 to its project's horizon (rectangular);
- activities sit on leaf elements inside the baseline, and every dependency joins existing activities and is met by the baseline dates.

Synthetic-only rules, on the leaf elements, which hold because every simulated history runs to completion:

- ΣPV and ΣEV reconcile to the element's BAC to the cent;
- PV is zero after the planned duration; PV, EV and AC are non-negative;
- a project that runs past its baseline ends on a period that earned value.

## How the simulation works

The simulation is split so a reader can follow one idea at a time. Every concept below is *latent* — none appears in the output.

1. **Partition.** Project BAC is split across WBS elements with a Dirichlet draw (`partition_bac`), then each WBS gets an overlapping planned window across the 60-month baseline (`make_wbs_windows`).
2. **Work packages (WPs).** Each WBS gets 5–20 WPs (more for larger WBS elements). A WP has a budget, planned start, duration (1–12 months, see `WP_DURATION_*`), an **earned-value technique** (0/100, 50/50, weighted milestone, percent complete or LOE — short techniques only on short WPs), a resource-consumption shape, and a persistent cost factor.
3. **Schedule behavior `g(t)`.** Each WP gets a monotone time warp mapping elapsed time to technical progress. It is drawn from the scenario's `g_probs`:

   | Kind | Behavior |
   |---|---|
   | `on_time` | Progress tracks the plan. |
   | `minor_delay` | Starts progressing after a right-tailed delay. |
   | `slow` | Constant slower rate; takes `1 + slip` times the planned duration. |
   | `ahead` | Modestly faster than plan (deliberately a thinner tail than delay). |
   | `recover` | Slow early, faster late. Faster-than-plan months carry an expediting cost premium. |
   | `stall` | Progress pauses for a right-tailed length, then resumes. |

   Slippage magnitudes are bounded **Beta** draws with most mass near the mild end and a thin, substantially late tail (`G_RIGHT_TAIL`), scaled per scenario by `g_tail_scale`. LOE earns with the passage of time and ignores `g(t)`.
4. **Finish-to-Start logic.** Each WBS is `parallel` (no links), `mixed_fs` or `fs_heavy` (`WBS_LOGIC_PROFILES`). A zero-lag FS edge is only added when the *planned* dates already allow it, so PV is never rescheduled to manufacture logic. During execution a successor cannot start before its predecessor actually finishes — it is pushed right only when the predecessor is late, never pulled early. LOE is excluded from the network.
5. **Dynamic reporting horizon.** The engine determines the month in which the last EV is earned, then reports through `max(planned duration, final EV month)`. PV stays on the baseline and is zero afterward; EV and AC continue past month 60 when execution requires it, so late projects genuinely run long and every WBS reaches 100% EV. There is no horizon input.
6. **Cost.** AC follows the *resource* curve at actual progress × the WP cost factor × a project-wide monthly effect (drift, noise and sparse cost shocks shared by all WBS elements) × the recovery premium, plus occasional cost-only rework (AC rises, EV does not).
7. **Rounding.** Monthly values are rounded to cents and the residual is applied to the last non-zero month so PV and EV reconcile exactly. When a negative residual is larger than that month's value, it is taken from earlier months instead, leaving each month that had value with at least one cent where the total allows it.
8. **Native format.** The simulated WBS elements become the leaves of a dotted WBS tree whose shape is drawn from its own random stream, so the tree never moves the amounts. Parents and cumulative values are summed in integer cents. Each latent work package is published as a baseline activity, and its FS predecessor as a dependency.

### Optional conditions

Three project-level conditions are off by default, so the default output has none of them. Each draws from its own random stream, so switching one on moves no other draw.

| Condition | What happens | Turn it on with |
|---|---|---|
| Standing cost | Part of a WP's budget pays for a crew that stays on the job. It accrues every month the WP is open, so a stalled month still costs money and a late WP costs more. LOE has none. | `cost.standing_share_range` |
| Project-wide slowdowns | For a few months at a time, all of a project's work moves at a fraction of its usual pace, so its WBS elements fall behind together. LOE is unaffected. | `project_pace.events_per_year` |
| Links between WBS elements | A WP can also wait for a WP in another element. The links appear in `dependencies`; the baseline never moves. | `logic.cross_wbs_link_probability` |

[`examples/stalls_and_shared_conditions.toml`](examples/stalls_and_shared_conditions.toml) turns on all three, with fewer WPs per element so that one WP's stall is visible in the element's monthly report:

```bash
uv run python generate_evm.py --projects-per-scenario 3 --settings examples/stalls_and_shared_conditions.toml --out output
```

Its values are invented, not calibrated to real projects.

A month with cost and no earned value is not always a stall: a weighted-milestone or 0/100 WP spends while it works and earns only at its milestone. To see standing cost by itself, also set `evt.longer_probs`, `evt.two_month_probs` and `evt.one_month_probs` to percent complete and LOE only.

### Reproducibility

Each scenario draws from its own generator seeded by `(master seed, CRC32 of the scenario name)`, extended by the project's number within the scenario after the first, so other scenarios never change its random draws. Its position in the run still matters: `project_id` and the BAC-partition style are both assigned by position (the four styles cycle in order, and move on by one for each further project of a scenario), so a scenario reproduces exactly when it keeps its position and changes when it moves. Within a scenario, the order of random draws is part of the contract: adding or reordering a draw in the engine alters every dataset generated from the same seed.

## Tuning the assumptions

All assumptions live in `synthetic_evm/config.py`; the engine only converts them into PV/EV/AC.

| To change… | Edit |
|---|---|
| Default project shape | `DEFAULT_TOTAL_BAC`, `DEFAULT_PLAN_MONTHS`, `DEFAULT_N_WBS` (or pass them to `generate_portfolio`) |
| The WP duration mix (default 1–12 months, mean ≈ 6.9) | `WP_DURATION_MONTHS` and `WP_DURATION_PROBS` (equal length, sum to 1) |
| The shape of the delay tail | `G_RIGHT_TAIL` |
| How severe a scenario's delay tail is, without changing its mix of g(t) kinds | that scenario's `g_tail_scale` |
| How often each kind of schedule behavior occurs | that scenario's `g_probs` |
| Cost level, volatility, shocks, rework, recovery premium | the other `ScenarioConfig` fields (documented on the class) |
| How much of each WBS is FS-linked | `WBS_LOGIC_PROFILES` (`weight` is the archetype mix, `link_probability` the per-WP link chance) |
| Add a scenario | add a `ScenarioConfig` entry to `SCENARIOS` |
| Any other number the engine draws with (BAC split concentrations, WBS window spread, WP count formula, curve shapes, EVT mix, `g(t)` caps and rates, cost noise and shock lengths, FS predecessor preference) | the matching group of `GeneratorSettings`; pass it as `generate_portfolio(settings=...)` (see [Settings files](#settings-files)) |

### Settings files

`DEFAULT_SETTINGS` (a `GeneratorSettings`) holds every number that shapes a random draw, grouped by mechanism: `partition`, `wbs_windows`, `work_packages`, `spread`, `evt`, `time_warp`, `cost`, `logic` and `project_pace`. Each field is documented on its dataclass, and the defaults reproduce the committed sample exactly. To run an experiment without editing the package, keep only the overrides in a TOML file:

```toml
[cost]
period_noise_sd = 0.02
shock_length_range = [1, 4]

[time_warp]
stall_start_range = [0.10, 0.60]
```

Read it with `load_settings("experiment.toml")` and pass the result as `settings=`. Unknown groups or fields and out-of-range values raise `ValueError`. `settings_to_dict` returns the full settings as plain data for a run manifest.

`g_tail_scale` is the knob that separates, for example, `combined_overrun` and `schedule_slip` (larger tails) from `ahead_of_plan` and `efficient_execution` (smaller ones).

## Use from Python

```python
from synthetic_evm import export_csvs, generate_portfolio, leaf_periods

data = generate_portfolio(
    seed=12345
)  # also: scenarios=[...], total_bac=, plan_months=, n_wbs=, settings=, start_date=, projects_per_scenario=

reports = data["reports"]

# Cumulative S-curves for one project: its root element "1"
p1 = reports[(reports["project_id"] == "P001") & (reports["wbs_id"] == "1")]
s_curves = p1.set_index("period")[["PV_cum", "EV_cum", "AC_cum"]]

# Leaf elements as a long table of incremental values
leaves = leaf_periods(data)

export_csvs(data, "output")
```

`synthetic_evm_generator.py` is a thin alias that re-exports the public API from `synthetic_evm`; import from `synthetic_evm` directly.

## Development

```bash
uv sync --locked      # runtime and dev dependencies, pinned by uv.lock
uv run pytest         # tests
uv run ruff check .   # lint
```

[docs/TESTING.md](docs/TESTING.md) is the test plan: what each module protects, the concepts behind the numerical checks, and how CI runs them (`.github/workflows/ci.yml`).

## Project layout

| Path | Responsibility |
|---|---|
| `synthetic_evm/config.py` | Scenario assumptions, WP-duration mix, `g(t)` tail shape, WBS logic mix, and the engine settings (`GeneratorSettings`, `load_settings`). Assumptions only — no mechanics. |
| `synthetic_evm/engine.py` | Latent WPs, `g(t)`, FS propagation, and the PV/EV/AC simulation. Never touches the public contract. |
| `synthetic_evm/generator.py` | Public output assembly, cent reconciliation and `validate_portfolio`. |
| `synthetic_evm/native.py` | The dotted WBS tree, roll-ups, cumulative values and `leaf_periods`. |
| `synthetic_evm/io.py` | CSV export only. |
| `synthetic_evm/charts_workbook.py` | Overwrites the charts workbook's `pCsvPath` Power Query parameter with the path of the CSV just written. |
| `generate_evm.py` | Thin command-line runner. |
| `examples/` | Settings files to start from. |
| `tests/` | Pytest suite, described in `docs/TESTING.md`. |
| `.github/workflows/ci.yml` | CI: tests on Python 3.12 to 3.14, and lint. |
| `pyproject.toml`, `uv.lock` | Dependencies (single source), build backend, and pytest and ruff settings; the lock pins versions for CI. |
| `synthetic_evm_generator.py` | Alias re-exporting the public API (`generate_portfolio`, `validate_portfolio`, `export_csvs`). |
| `synthetic_evm_output/` | Committed sample output (default seed), `monthly.xlsx` (a PivotTable demo over it) and `monthly_charts.xlsx` (the charts workbook). |
| `EVM Concepts Graphs.xlsx` | Hand-built workbook illustrating EVM concepts. |
| `docs/TESTING.md` | The test plan. |
| `docs/WORKBOOK_REVIEW.md` | Suggested changes to the workbook, mapped to the Lambda Catalog design principles. |

## The pivot demo

`synthetic_evm_output/monthly.xlsx` is an Excel demo built on the sample `monthly` table of schema 0.1, before the native format; its saved data and query still have that layout (`month`, two-digit `wbs_id`, incremental `PV`, `EV`, `AC`), and the CSV it reads is no longer generated. Rebuild its query on `reports.csv` to use it with current runs. A Power Query named `monthly` loads `monthly.csv` into a table on the `monthly` sheet, and `Sheet1` summarizes it: a PivotTable of total AC, PV and EV by month, a `project_id` filter and slicer, and a line PivotChart of the three series.

The query reads the CSV from a fixed path on the machine where the workbook was built, and it types `wbs_id` as a whole number. To refresh the demo against your own copy, open *Data → Queries & Connections*, edit the `monthly` query's `Source` step to point at your `monthly.csv`, set `wbs_id` to Text if you need the leading zero, and choose *Refresh All*.

## The charts workbook

`synthetic_evm_output/monthly_charts.xlsx` is the workbook for pivots and charts over `reports.csv`. It holds one Power Query parameter, `pCsvPath` (text), and nothing else until you build on it: define a query with `Source = Csv.Document(File.Contents(pCsvPath), ...)`, load it, and build the PivotTable and charts on that query.

Each run of `generate_evm.py` overwrites `pCsvPath` with the absolute path of the `reports.csv` it just wrote. Only that parameter changes: queries, pivots and charts are left as they are, and nothing is refreshed, so use *Data → Refresh All* to load the new run. Until a run has replaced it, the parameter holds a placeholder path.

The overwrite drives desktop Excel through `pywin32`, so it runs on Windows with Excel 2016 or later; on Windows, `uv sync` installs `pywin32` for you. Close the workbook in Excel first, or the run reports that it was not updated. On any other platform, or when Excel or `pywin32` is unavailable, the run says the workbook was not updated and carries on: the CSVs are written either way. The workbook is only touched when it sits beside the CSVs the run writes, so `--out some_other_dir` leaves it alone.

## The concepts workbook

`EVM Concepts Graphs.xlsx` is **independent of the generator**: it does not read the CSVs. A single `Chart Data` sheet drives seven chart sheets (Program Baseline, Collected Data, Variances, Earned Schedule, Future Actuals and EV, Rebaselining, Complete) that build up the EVM story one concept at a time. Its inputs are the labelled cells at the top-left of `Chart Data` (planned duration, BAC, baseline-change point, actual duration and cost, "now", and the sigmoid truncation parameters that shape the S-curves); the `Cumulative_EVM` table beside them holds the PV/EV/AC curves and derived CPI, SPI and earned schedule. [`docs/WORKBOOK_REVIEW.md`](docs/WORKBOOK_REVIEW.md) lists suggested improvements.
