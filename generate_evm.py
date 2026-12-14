"""Command-line entry point for the synthetic EVM generator.

Examples
--------
Generate the default portfolio with a new random seed::

    uv run python generate_evm.py --seed 12345 --out output

Generate only selected scenarios::

    uv run python generate_evm.py --seed 42 --scenarios nominal combined_overrun --out output

The reporting life is derived automatically from the simulated EV behavior.

If a ``monthly_charts.xlsx`` sits beside the CSVs, its ``pCsvPath`` Power Query parameter is pointed at the
new ``reports.csv`` (Windows with desktop Excel; see ``synthetic_evm/charts_workbook.py``).
"""

from __future__ import annotations

import argparse

from synthetic_evm import DEFAULT_SEED, export_csvs, generate_portfolio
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
    args = parser.parse_args()

    data = generate_portfolio(
        seed=args.seed,
        scenarios=args.scenarios,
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
