"""Named time-series chart selections shared by the desktop and CLI."""

from shoalsim.analysis.run_analysis import (
    AGGREGATE_METRICS,
    CHART_METRICS,
    METRICS,
    STRUCTURE_METRICS,
)

DEFAULT_CHART_COLUMNS = (0, 1)


def _aggregate_options() -> dict[str, tuple[int, ...]]:
    """
    Collect aggregate series and their comparisons with whole-population series.

    :return: Chart names mapped to their metric columns.
    """
    options = {}
    next_column = len(METRICS) + len(STRUCTURE_METRICS)
    for population_column, aggregates in enumerate(AGGREGATE_METRICS):
        columns = tuple(range(next_column, next_column + len(aggregates)))
        for column in columns:
            options[CHART_METRICS[column].heading] = (column,)

        metric = METRICS[population_column]
        options[f"{metric.label} · population and groups"] = (
            population_column,
            *columns,
        )
        next_column += len(columns)

    return options


CHART_GROUPS = {
    "Whole-population behaviour": {
        **{metric.heading: (index,) for index, metric in enumerate(METRICS)},
        "Polarisation and rotational order": DEFAULT_CHART_COLUMNS,
    },
    "Population spatial structure": {
        metric.heading: (index,)
        for index, metric in enumerate(STRUCTURE_METRICS, start=len(METRICS))
    },
    "Aggregate group behaviour and comparisons": _aggregate_options(),
}
CHART_OPTIONS = {
    name: columns for group in CHART_GROUPS.values() for name, columns in group.items()
}
