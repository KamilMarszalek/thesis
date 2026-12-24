"""Closed sets of values the engine stores and the API returns.

Each alias becomes a named type in the OpenAPI schema, so the frontend gets the same set. A value
added here fails the frontend type check until every label map handles it.
"""

from typing import Literal

type AppState = Literal[
    "INITIALIZING", "WARMING_UP", "READY", "RUNNING", "DEGRADED", "PAUSED", "ERROR"
]
type SessionMode = Literal["live", "replay", "demo"]
type CycleKind = Literal["LIVE", "CATCH_UP", "WARMUP", "REPLAY"]
type CycleStatus = Literal["COMPLETED", "FAILED"]
type DataStatus = Literal["OK", "DEGRADED", "STALE", "ERROR"]
type EventLevel = Literal["INFO", "WARNING", "ERROR"]
type EventKind = Literal[
    "SESSION_CREATED",
    "SESSION_RESTORED",
    "STATE",
    "WARMUP_DONE",
    "RISK_HALT",
    "CYCLE_FAILED",
    "ALLOCATION",
]
type OrderSide = Literal["BUY", "SELL"]
type OrderStatus = Literal["PENDING", "FILLED", "PARTIAL", "BLOCKED", "FORCED_EXIT", "MISSED"]
type PositionSide = Literal["LONG", "SHORT"]
type Sleeve = Literal["A", "B"]
type AllocationSource = Literal["package", "user"]
