"""Native-format EVM report assembly: the dotted WBS tree, roll-ups and cumulative values.

Real EVM submissions report every level of the WBS each period, with both
current-period and cumulative-to-date values, and encode the tree in the WBS id
itself: ``1.2.3`` is a child of ``1.2``, which is a child of the project root
``1``. The engine simulates only the leaf elements; this module builds the
tree around them and rolls the leaf values up.

All roll-up arithmetic runs in integer cents, so a parent's value equals the sum
of its children's to the cent and a cumulative value equals the sum of the
current-period values before it.
"""

from __future__ import annotations

from typing import List, Mapping, Sequence

import numpy as np
import pandas as pd

from .config import WbsTreeSettings

# The project's root WBS element. Every other id extends it with ``.<n>``.
ROOT_WBS_ID = "1"
WBS_SEPARATOR = "."
AMOUNT_COLUMNS = ("PV", "EV", "AC")
CURRENT_SUFFIX = "_cur"
CUMULATIVE_SUFFIX = "_cum"


def wbs_sort_key(wbs_id: str) -> tuple[int, ...]:
    """Sort key that puts dotted WBS ids in tree order (``1.2`` before ``1.10``)."""
    return tuple(int(part) for part in wbs_id.split(WBS_SEPARATOR))


def parent_of(wbs_id: str) -> str | None:
    """The id of the element's parent, or ``None`` for a root."""
    head, sep, _ = wbs_id.rpartition(WBS_SEPARATOR)
    return head if sep else None


def level_of(wbs_id: str) -> int:
    """The element's level: 1 for the root, 2 for its children, and so on."""
    return wbs_id.count(WBS_SEPARATOR) + 1


def build_leaf_ids(
    n_leaves: int,
    rng: np.random.Generator,
    settings: WbsTreeSettings,
) -> List[str]:
    """Assign dotted ids to the simulated leaf elements, grouped under level-2 parents.

    The leaves keep their order (which follows their planned start) and are cut
    into a random number of consecutive groups, each with at least one leaf, so
    the tree reads like a WBS organized by phase or major system. Leaf ``j`` of
    group ``g`` gets the id ``1.g.j``.

    Parameters
    ----------
    n_leaves : int
        Number of simulated (leaf) WBS elements.
    rng : numpy.random.Generator
        Random stream for the tree shape only, so the shape never moves the
        simulated amounts.
    settings : WbsTreeSettings
        Bounds on the number of level-2 groups.

    Returns
    -------
    list of str
        One id per leaf, in leaf order.
    """
    low, high = settings.group_count_range
    n_groups = min(int(rng.integers(low, high + 1)), n_leaves)
    cuts = np.sort(rng.choice(np.arange(1, n_leaves), size=n_groups - 1, replace=False))
    sizes = np.diff(np.r_[0, cuts, n_leaves])

    ids: List[str] = []
    for group, size in enumerate(sizes, start=1):
        ids.extend(
            f"{ROOT_WBS_ID}{WBS_SEPARATOR}{group}{WBS_SEPARATOR}{leaf}"
            for leaf in range(1, int(size) + 1)
        )
    return ids


def all_wbs_ids(leaf_ids: Sequence[str]) -> List[str]:
    """Every element of the tree implied by ``leaf_ids``, ancestors included, in tree order."""
    ids = set()
    for leaf in leaf_ids:
        node: str | None = leaf
        while node is not None:
            ids.add(node)
            node = parent_of(node)
    return sorted(ids, key=wbs_sort_key)


def build_wbs_table(project_id: str, leaf_bac_cents: Mapping[str, int]) -> pd.DataFrame:
    """The ``wbs`` rows of one project: every element with its parent, level and BAC.

    A parent's BAC is the sum of its leaves' BAC, in cents.
    """
    ids = all_wbs_ids(list(leaf_bac_cents))
    leaves = set(leaf_bac_cents)
    bac_cents = dict.fromkeys(ids, 0)
    for leaf, cents in leaf_bac_cents.items():
        node: str | None = leaf
        while node is not None:
            bac_cents[node] += int(cents)
            node = parent_of(node)

    return pd.DataFrame(
        {
            "project_id": project_id,
            "wbs_id": ids,
            "parent_wbs_id": [parent_of(i) for i in ids],
            "level": [level_of(i) for i in ids],
            "is_leaf": [i in leaves for i in ids],
            "BAC": [bac_cents[i] / 100 for i in ids],
        }
    )


def build_report_rows(
    project_id: str,
    leaf_cents: Mapping[str, Mapping[str, np.ndarray]],
    period_ends: Sequence[str],
) -> pd.DataFrame:
    """The ``reports`` rows of one project: every element, every period, current and cumulative.

    Parameters
    ----------
    project_id : str
        Project the rows belong to.
    leaf_cents : Mapping
        ``leaf_id -> {"PV": cents, "EV": cents, "AC": cents}``, each an integer
        array of current-period amounts, one value per period.
    period_ends : sequence of str
        ISO date of each period's end, one per period.

    Returns
    -------
    pandas.DataFrame
        Rows in tree order, then period order.
    """
    n_periods = len(period_ends)
    ids = all_wbs_ids(list(leaf_cents))
    totals = {
        i: {c: np.zeros(n_periods, dtype=np.int64) for c in AMOUNT_COLUMNS} for i in ids
    }
    for leaf, amounts in leaf_cents.items():
        node: str | None = leaf
        while node is not None:
            for column in AMOUNT_COLUMNS:
                totals[node][column] += np.asarray(amounts[column], dtype=np.int64)
            node = parent_of(node)

    frames = []
    periods = np.arange(1, n_periods + 1)
    for wbs_id in ids:
        frame = {
            "project_id": project_id,
            "wbs_id": wbs_id,
            "period": periods,
            "period_end": list(period_ends),
        }
        for column in AMOUNT_COLUMNS:
            frame[column + CURRENT_SUFFIX] = totals[wbs_id][column] / 100
        for column in AMOUNT_COLUMNS:
            frame[column + CUMULATIVE_SUFFIX] = np.cumsum(totals[wbs_id][column]) / 100
        frames.append(pd.DataFrame(frame))
    return pd.concat(frames, ignore_index=True)


def period_end_dates(start_date: str, n_periods: int) -> List[str]:
    """ISO dates of the last day of each monthly period, starting in ``start_date``'s month."""
    first = pd.Timestamp(start_date).to_period("M")
    return [str((first + k).end_time.date()) for k in range(n_periods)]


def leaf_periods(data: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Leaf elements' current-period PV, EV and AC: the long table most models consume.

    Parameters
    ----------
    data : Mapping
        A portfolio from ``generate_portfolio`` (or read back from its CSVs).

    Returns
    -------
    pandas.DataFrame
        Columns ``project_id``, ``wbs_id``, ``period``, ``PV``, ``EV``, ``AC``,
        incremental, one row per leaf element and period.
    """
    wbs = data["wbs"]
    leaves = wbs.loc[wbs["is_leaf"].astype(bool), ["project_id", "wbs_id"]]
    reports = data["reports"].merge(leaves, on=["project_id", "wbs_id"], how="inner")
    renamed = {column + CURRENT_SUFFIX: column for column in AMOUNT_COLUMNS}
    columns = ["project_id", "wbs_id", "period", *renamed]
    return reports[columns].rename(columns=renamed).reset_index(drop=True)
