"""The readings marked Playground are the ones in runs/playground-series-s6e11/ledger.jsonl."""
import pytest

from slayer.board import board_stall


def readings(*pairs):
    return [{"candidate": name, "cv": cv, "public_score": public} for name, cv, public in pairs]


PLAYGROUND = readings(
    ("blend-r0", 0.94688, 0.94717), ("blend-r1", 0.94726, 0.94750), ("blend-r2", 0.94734, 0.94763),
    ("blend-r4", 0.94923, 0.94983), ("blend-r6", 0.94969, 0.95066), ("blend-r13", 0.95004, 0.95069),
    ("blend-r17", 0.95022, 0.95073), ("blend-r20", 0.95073, 0.95060), ("blend-r29", 0.95080, 0.95107))


def test_playground_stall_is_flagged_at_the_third_flat_reading():
    assert board_stall(PLAYGROUND[:7]) is None  # two flat readings are not enough
    assert board_stall(PLAYGROUND[:8]) == {"since": "blend-r6", "readings": 3, "cv_gain": pytest.approx(0.00104),
                                           "public_gain": pytest.approx(0.00007)}


def test_a_board_that_moves_again_ends_the_stall():
    assert board_stall(PLAYGROUND) is None


def test_cv_and_board_rising_together_are_not_a_stall():
    assert board_stall(PLAYGROUND[:5]) is None
    close = readings(("a", 0.9500, 0.9500), ("b", 0.9501, 0.95005), ("c", 0.9502, 0.9501), ("d", 0.95025, 0.95015))
    assert board_stall(close) is None  # CV is ahead by less than the board's noise


def test_flat_cv_on_a_flat_board_is_not_a_stall():
    assert board_stall(readings(*[(f"r{i}", 0.95, 0.94) for i in range(6)])) is None


def test_a_falling_board_without_a_cv_gain_is_not_a_stall():
    """Nothing to distrust: CV never claimed a gain, even though the two drifted apart."""
    assert board_stall(readings(*[(f"r{i}", 0.95, 0.94 - i * 0.0005) for i in range(5)])) is None
    assert board_stall(readings(*[(f"r{i}", 0.95 + i * 0.00004, 0.94 - i * 0.0005) for i in range(5)])) is None


def test_a_gain_of_exactly_the_noise_moves_the_board():
    """0.95171 - 0.95151 is 0.00019999999999997797 in floats."""
    rows = readings(("a", 0.9500, 0.95151), ("b", 0.9510, 0.95171), ("c", 0.9511, 0.95150), ("d", 0.9512, 0.95150))
    assert board_stall(rows) is None  # only two readings since "b"


def test_readings_without_a_public_score_are_skipped():
    failed = {"candidate": "failed", "cv": 0.99, "public_score": None}
    assert board_stall([failed]) is None
    assert board_stall([failed, *PLAYGROUND[:7], failed]) is None
    assert board_stall([failed, *PLAYGROUND[:8], failed])["cv_gain"] == pytest.approx(0.00104)


def test_no_submissions_is_not_a_stall():
    assert board_stall([]) is None
