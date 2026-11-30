import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from mapfurniture import add_north_arrow, add_scale_bar, nice_length


@pytest.mark.parametrize(
    ("width_m", "expected"),
    [
        (100_000, 20_000),
        (50_000, 10_000),
        (12_000, 2_000),
        (30_000, 5_000),
        (4_000, 500),
    ],
)
def test_nice_length_is_round_and_under_the_share(width_m, expected):
    assert nice_length(width_m) == expected


def test_scale_bar_label_switches_to_metres_under_1_km():
    fig, ax = plt.subplots()
    ax.set_xlim(0, 3_000)
    bar = add_scale_bar(ax)
    assert bar.txt_label.get_text() == "500 m"
    ax.set_xlim(0, 300_000)
    assert add_scale_bar(ax).txt_label.get_text() == "50 km"
    add_north_arrow(ax, halo="white")
    plt.close(fig)
