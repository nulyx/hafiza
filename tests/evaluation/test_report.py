from hafiza.evaluation.report import compare


def test_report_shows_both_models_side_by_side():
    def results(value, external):
        metrics = dict.fromkeys(
            ("balanced_accuracy", "auc", "sensitivity_ad", "sensitivity_cn"), value
        )
        return {
            "mean": metrics,
            "datasets": {"OASIS": metrics},
            "external": metrics if external else None,
        }

    text = compare(results(0.8123, True), results(0.7, True))
    assert text.count("CNN") == text.count("baseline") == 3
    assert "0.812" in text
    assert "External hospital" not in compare(results(0.8, False), results(0.7, False))
