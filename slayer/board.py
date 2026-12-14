"""Notices when CV keeps rising and the public board does not follow."""

BOARD_NOISE = 2e-4   # decision 0010: a smaller difference on the public board is not read as a result
STALL_READINGS = 3   # one or two flat readings happen by chance


def board_stall(submissions: list[dict], noise: float = BOARD_NOISE, readings: int = STALL_READINGS) -> dict | None:
    """What CV claims to have gained since the board last moved, or None while the two agree.

    `submissions` are in order and measure CV the same way. The board moved at the last reading that beat the one it is
    compared with by at least the noise, so a lucky gain inside the noise does not hide a stall.
    """
    scored = [s for s in submissions if s["public_score"] is not None]
    start = 0
    for index, entry in enumerate(scored):
        if _gain(entry, scored[start], "public_score") >= noise:
            start = index
    later = scored[start + 1:]
    if len(later) < readings:
        return None
    cv_gain = max(_gain(s, scored[start], "cv") for s in later)
    public_gain = max(_gain(s, scored[start], "public_score") for s in later)
    if cv_gain < noise or round(cv_gain - public_gain, 6) < noise:
        return None
    return {"since": scored[start]["candidate"], "readings": len(later), "cv_gain": cv_gain, "public_gain": public_gain}


def _gain(entry: dict, start: dict, key: str) -> float:
    return round(entry[key] - start[key], 6)  # Kaggle shows five decimals, and float dust must not decide
