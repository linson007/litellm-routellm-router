from enum import StrEnum


class RoutingMode(StrEnum):
    """Cost/quality tradeoff modes inspired by Azure Model Router."""

    QUALITY = "quality"
    BALANCED = "balanced"
    COST = "cost"
