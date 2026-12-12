"""Approved Yahoo symbol transitions for stable canonical asset IDs."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TickerTransition:
    predecessor: str
    successor: str
    effective: str
    hold_return: bool


TRANSITIONS = {
    # Sempreon investor FAQ confirms the ticker change and unchanged CUSIP.
    "EQH04fee7d605d3a75a": TickerTransition("MGPI", "CASK", "2026-11-02", False),
    # B3 circular 022/2026-VPE specifies a new ISIN and 100-share quote factor.
    "EQH4c059c131886d86a": TickerTransition("RAIZ4.SA", "RAIZ55.SA", "2026-11-03", True),
}


def for_record(record):
    transition = TRANSITIONS.get(record["asset_id"])
    if transition and transition.successor == record.get("yahoo_ticker"):
        return transition
    return None
