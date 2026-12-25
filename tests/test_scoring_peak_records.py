"""The committed scoring-step memory records hold what the documentation says about them.

``scripts/measure_scoring_peak.py`` writes them, one per mlx version. Nothing is measured here.
"""

import itertools
import json
from pathlib import Path

import pytest

from mlx_quant_fidelity.probes.kv import _LOGITS_ARRAYS_PER_WINDOW

RECORDS = Path(__file__).resolve().parents[1] / "_artifacts" / "samples" / "scoring_peak"
PATHS = sorted(RECORDS.glob("*.json"))


def test_every_measured_mlx_version_has_a_record():
    """Reds if one of the three records moves or is renamed, which would leave the checks below
    without that file."""
    required = {"mlx-0.31.2.json", "mlx-0.32.5.json", "mlx-0.33.0.json"}
    assert required <= {path.name for path in PATHS}


@pytest.mark.parametrize("path", PATHS, ids=lambda path: path.stem)
def test_record_names_its_version_and_covers_every_lane(path):
    """Reds if a record is filed under another mlx version, or was taken with a row left out or
    with fewer than 20 repeats, so that its highest peak says less than the documentation does."""
    record = json.loads(path.read_text())
    assert path.name == f"mlx-{record['mlx']}.json"
    assert record["mlx_lm"]
    assert record["repeats"] >= 20
    lanes = ("stress", "stress --control", "deployment", "deployment --control", "weights")
    every_row = itertools.product(
        ("random arrays", "random Llama"), lanes, ("64x32000", "511x15000"), (1, 3)
    )
    rows = [(row["stand_in"], row["lane"], row["size"], row["chunks"]) for row in record["rows"]]
    assert sorted(rows) == sorted(every_row)


@pytest.mark.parametrize("path", PATHS, ids=lambda path: path.stem)
def test_every_row_measured_the_two_steps_it_names(path):
    """Reds if the present step was measured in place of the earlier one, whose median is above the
    present step's highest peak in every row, if the earlier step's highest of all is not the
    highest of its rows, or if the present step's peak leaves out the two logits arrays that every
    step holds."""
    record = json.loads(path.read_text())
    rows = record["rows"]
    earlier = [row for row in rows if not row["earlier"]["median"] > row["present"]["highest"]]
    assert earlier == []
    assert max(row["earlier"]["highest"] for row in rows) == record["highest"]["earlier"]
    present = [row for row in rows if not row["present"]["lowest"] > 2]
    assert present == []


@pytest.mark.parametrize("path", PATHS, ids=lambda path: path.stem)
def test_present_step_stays_below_what_the_memory_check_counts(path):
    """Reds if a record shows the present step at or above the arrays the memory check counts, or
    if the count is lowered to a recorded peak."""
    record = json.loads(path.read_text())
    peaks = {
        f"{row['stand_in']}, {row['lane']}, {row['size']}, {row['chunks']} in a row, {name}": peak
        for row in record["rows"]
        for name, peak in row["present"].items()
    }
    peaks["highest of all"] = record["highest"]["present"]
    assert max(row["present"]["highest"] for row in record["rows"]) == peaks["highest of all"]
    too_high = {name: peak for name, peak in peaks.items() if not peak < _LOGITS_ARRAYS_PER_WINDOW}
    assert too_high == {}
