from hafiza.evaluation.report import compare


def test_report_shows_models_side_by_side():
    def results(value, external):
        metrics = dict.fromkeys(
            ("balanced_accuracy", "auc", "sensitivity_ad", "sensitivity_cn"), value
        )
        return {
            "mean": metrics,
            "datasets": {"OASIS": metrics},
            "external": metrics if external else None,
        }

    text = compare({"baseline": results(0.7, True), "brain": results(0.8123, True)})
    assert text.count("brain") == text.count("baseline") == 3
    assert "0.812" in text
    assert "External hospital" not in compare({"brain": results(0.8, False)})
