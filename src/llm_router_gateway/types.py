from enum import StrEnum


class RouterBackend(StrEnum):
    """Available routing implementations."""

    HEURISTIC = "heuristic"
    ROUTELLM_MF = "routellm-mf"


class RoutingMode(StrEnum):
    """Cost/quality tradeoff modes inspired by Azure Model Router."""

    QUALITY = "quality"
    BALANCED = "balanced"
    COST = "cost"
