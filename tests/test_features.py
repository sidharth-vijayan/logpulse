from collections import Counter

from logpulse.features import BURST_LOOKBACK, STAT_COLUMNS, FeatureSpace
from logpulse.windows import Window


def window(
    counts: dict[int, int], total: int | None = None, errors: int = 0, warnings: int = 0
) -> Window:
    return Window(
        key="w",
        counts=Counter(counts),
        total=sum(counts.values()) if total is None else total,
        errors=errors,
        warnings=warnings,
    )


def test_fit_learns_sorted_template_ids_and_column_layout() -> None:
    space = FeatureSpace.fit([window({5: 1, 2: 3}), window({9: 2, 2: 1})])
    assert space.template_ids == (2, 5, 9)
    assert space.columns == ["template_2", "template_5", "template_9", *STAT_COLUMNS]


def test_transform_counts_ratios_and_unseen_templates() -> None:
    space = FeatureSpace((2, 5, 9))
    # Templates 7 and 8 were never seen in training; 2 of the 10 events have no template.
    (row,) = space.transform([window({2: 4, 9: 1, 7: 2, 8: 1}, total=10, errors=2, warnings=3)])
    assert dict(zip(space.columns, row, strict=True)) == {
        "template_2": 4,
        "template_5": 0,
        "template_9": 1,
        "total": 10,
        "errors": 2,
        "warnings": 3,
        "error_ratio": 0.2,
        "warning_ratio": 0.3,
        "unique_templates": 4,
        "unseen_templates": 2,
        "burst": 1.0,
    }


def test_burst_compares_volume_with_the_previous_windows() -> None:
    space = FeatureSpace((1,))
    burst = space.columns.index("burst")
    rising = space.transform([window({1: n}) for n in (10, 20, 30)])
    assert rising[:, burst].tolist() == [1.0, 2.0, 2.0]
    # Only the last BURST_LOOKBACK windows count: the opening 1000 has dropped out.
    totals = [1000, *[1] * BURST_LOOKBACK, 2]
    assert space.transform([window({1: n}) for n in totals])[-1, burst] == 2.0


def test_empty_windows_do_not_divide_by_zero() -> None:
    space = FeatureSpace((1,))
    matrix = space.transform([window({}), window({}), window({1: 3})])
    assert matrix[:, space.columns.index("burst")].tolist() == [0.0, 0.0, 3.0]
    assert matrix[:2].tolist() == [[0.0] * len(space.columns)] * 2


def test_sessions_have_no_burst() -> None:
    windows = [window({1: n}) for n in (10, 20, 30)]
    space = FeatureSpace.fit(windows, sessions=True)
    assert space.transform(windows)[:, space.columns.index("burst")].tolist() == [1.0] * 3
