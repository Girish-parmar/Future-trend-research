"""Contract specifications and cost assumptions.

Numbers are CME specs for the micro contracts (verify them on the CME product
pages before relying on them). Fees are an all-in *assumption* per contract per
side (broker commission + exchange + clearing + regulatory) and should be
updated for your own broker.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ContractSpec:
    symbol: str
    name: str
    multiplier: float          # USD per 1.0 point of price
    tick_size: float           # minimum price increment (points)
    fee_per_side: float        # USD per contract per side, all-in assumption
    expiry_months: tuple       # listed months that we trade (1..12)
    roll_days_before_expiry: int = 5   # business days before last trade

    @property
    def tick_value(self) -> float:
        return self.multiplier * self.tick_size


SPECS: dict[str, ContractSpec] = {
    # Micro E-mini S&P 500: $5 x index, tick 0.25 = $1.25, quarterly H M U Z
    "MES": ContractSpec("MES", "Micro E-mini S&P 500", 5.0, 0.25, 0.85, (3, 6, 9, 12), 5),
    # Micro Gold: 10 troy oz, tick 0.10 = $1.00. Liquid months are even months;
    # we trade the quarterly cycle G J M Q V Z -> use (2, 4, 6, 8, 10, 12).
    "MGC": ContractSpec("MGC", "Micro Gold", 10.0, 0.10, 0.85, (2, 4, 6, 8, 10, 12), 5),
}


def get_spec(symbol: str) -> ContractSpec:
    try:
        return SPECS[symbol.upper()]
    except KeyError as exc:  # pragma: no cover - simple guard
        raise KeyError(f"Unknown symbol {symbol!r}. Known: {sorted(SPECS)}") from exc
