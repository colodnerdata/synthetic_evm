"""Command-line entry point for the synthetic EVM generator.

Examples
--------
Generate the default portfolio with a new random seed::

    uv run python generate_evm.py --seed 12345 --out output

Generate only selected scenarios::

    uv run python generate_evm.py --seed 42 --scenarios nominal combined_overrun --out output

Generate three projects per scenario with settings read from a file::

    uv run python generate_evm.py --projects-per-scenario 3 --settings examples/stalls_and_shared_conditions.toml --out output

The reporting life is derived automatically from the simulated EV behavior.

If a ``monthly_charts.xlsx`` sits beside the CSVs, its ``pCsvPath`` Power Query parameter is pointed at the
new ``reports.csv`` (Windows with desktop Excel; see ``synthetic_evm/charts_workbook.py``).
"""

from __future__ import annotations

import argparse

from synthetic_evm import DEFAULT_SEED, DEFAULT_SETTINGS, export_csvs, generate_portfolio, load_settings
from synthetic_evm.charts_workbook import update_charts_workbook


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate native-format synthetic EVM reports with their baseline schedule.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Master random seed.")
    parser.add_argument("--out", default="synthetic_evm_output", help="Output directory.")
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help="Scenario names to generate (one or more). Omit to generate all configured scenarios.",
    )
    parser.add_argument(
        "--projects-per-scenario",
        type=int,
        default=1,
        help="Independent projects drawn from each scenario.",
    )
    parser.add_argument(
        "--settings",
        default=None,
        help="TOML file of engine settings to override. Omit to use the defaults.",
    )
    args = parser.parse_args()

    data = generate_portfolio(
        seed=args.seed,
        scenarios=args.scenarios,
        settings=DEFAULT_SETTINGS if args.settings is None else load_settings(args.settings),
        projects_per_scenario=args.projects_per_scenario,
    )
    paths = export_csvs(data, args.out)

    horizons = data["reports"].groupby("project_id")["period"].max()
    print(f"Generated {len(data['projects'])} projects with seed {args.seed}.")
    print(
        "Dynamic reporting horizons: "
        f"{int(horizons.min())}-{int(horizons.max())} months across this portfolio."
    )
    print(f"Projects:     {paths['projects']}")
    print(f"WBS:          {paths['wbs']}")
    print(f"Reports:      {paths['reports']}")
    print(f"Activities:   {paths['activities']}")
    print(f"Dependencies: {paths['dependencies']}")
    charts = update_charts_workbook(paths["reports"])
    if charts:
        print(f"Charts:       {charts}")


if __name__ == "__main__":
    main()
