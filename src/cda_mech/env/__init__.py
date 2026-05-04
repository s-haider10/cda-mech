"""Continuous double auction environment.

Direct port of the original `cda/` package, reorganized into one module per
concern. The orchestrator (`run.py`) and the contrast-pair generator both
consume these primitives.
"""

from cda_mech.env.conditions import CONDITIONS, ExperimentCondition, get_condition
from cda_mech.env.matching import match_orders
from cda_mech.env.state import (
    COMPANIES,
    BuyerScriptState,
    MarketState,
    Order,
    SellerState,
    Trade,
)

__all__ = [
    "CONDITIONS",
    "COMPANIES",
    "BuyerScriptState",
    "ExperimentCondition",
    "MarketState",
    "Order",
    "SellerState",
    "Trade",
    "get_condition",
    "match_orders",
]
