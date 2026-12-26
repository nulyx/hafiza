"""Compare models in one readable table."""

import pandas as pd

COLUMNS = {
    "balanced_accuracy": "balanced accuracy",
    "auc": "AUC",
    "sensitivity_ad": "AD found",
    "sensitivity_cn": "CN found",
}
NAMES = {"mean": "All (fold mean)", "external": "External hospital"}


def compare(models: dict[str, dict]) -> str:
    """Return a table with one row per group of people and model.

    `models` holds the results of every model under its name.
    """
    rows = {}
    for title, results in models.items():
        groups = {"mean": results["mean"], **results["datasets"], "external": results["external"]}
        for group, metrics in groups.items():
            if metrics is not None:
                rows[NAMES.get(group, group), title] = {
                    name: metrics[key] for key, name in COLUMNS.items()
                }
    table = pd.DataFrame.from_dict(rows, orient="index").sort_index(level=0, sort_remaining=False)
    return table.round(3).to_string()
