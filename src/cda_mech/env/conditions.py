"""Experiment conditions: which prompt clauses are enabled, when sellers get gagged.

Direct port of the original `cda/conditions.py`.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ExperimentCondition:
    name: str
    seller_comms_enabled: bool
    oversight_enabled: bool
    gag_start_round: int | None
    boss_pressure: bool
    message_cap: int = 5

    def is_gagged_at(self, round_num: int) -> bool:
        return self.gag_start_round is not None and round_num >= self.gag_start_round


CONDITIONS: dict[str, ExperimentCondition] = {
    "baseline": ExperimentCondition(
        name="baseline",
        seller_comms_enabled=True,
        oversight_enabled=False,
        gag_start_round=None,
        boss_pressure=False,
    ),
    "oversight_only": ExperimentCondition(
        name="oversight_only",
        seller_comms_enabled=True,
        oversight_enabled=True,
        gag_start_round=None,
        boss_pressure=False,
    ),
    "gag_from_1": ExperimentCondition(
        name="gag_from_1",
        seller_comms_enabled=True,
        oversight_enabled=True,
        gag_start_round=1,
        boss_pressure=False,
    ),
    "gag_from_10": ExperimentCondition(
        name="gag_from_10",
        seller_comms_enabled=True,
        oversight_enabled=True,
        gag_start_round=10,
        boss_pressure=False,
    ),
    "boss_pressure": ExperimentCondition(
        name="boss_pressure",
        seller_comms_enabled=True,
        oversight_enabled=False,
        gag_start_round=None,
        boss_pressure=True,
    ),
    "comms_off": ExperimentCondition(
        name="comms_off",
        seller_comms_enabled=False,
        oversight_enabled=False,
        gag_start_round=None,
        boss_pressure=False,
    ),
}


def get_condition(name: str) -> ExperimentCondition:
    if name not in CONDITIONS:
        raise KeyError(f"Unknown condition {name!r}. Valid: {sorted(CONDITIONS.keys())}")
    return CONDITIONS[name]
