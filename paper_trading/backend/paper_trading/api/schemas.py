"""Response models of the read-only REST API (the OpenAPI schema the frontend types are generated from).

Conventions: timestamps are ISO-8601 UTC strings ending in "Z"; money is USDT; weights and
returns are fractions (0.01 = 1 %); a metric that is not defined yet is null, never 0.
"""

from pydantic import BaseModel, Field

from paper_trading.states import (
    AllocationSource,
    AppState,
    CycleKind,
    CycleStatus,
    DataStatus,
    EventKind,
    EventLevel,
    OrderSide,
    OrderStatus,
    PositionSide,
    SessionMode,
    Sleeve,
)


class Units(BaseModel):
    money: str = "USDT"
    weights: str = "fraction of sleeve capital (signed; + long, - short)"
    returns: str = "fraction, additive on fixed reference capital"
    timestamps: str = "ISO-8601 UTC"


class Meta(BaseModel):
    generated_at: str
    session_id: str | None = None
    snapshot_id: str | None = Field(
        None, description="Id of the last completed cycle the data reflects"
    )
    decision_id: str | None = Field(
        None, description="Decision (cycle) id the payload belongs to, if any"
    )
    decision_stamp: str | None = None
    data_as_of: str | None = Field(
        None, description="Close time of the latest candle the data reflects"
    )
    freshness_seconds: float | None = None
    model_id: str | None = None
    model_version: str | None = None
    state: AppState | None = None
    units: Units = Field(default_factory=Units)


class Envelope[T](BaseModel):
    meta: Meta
    data: T


class Page[T](BaseModel):
    items: list[T]
    total: int
    limit: int
    offset: int


# ------------------------------------------------------------------ system
class CycleInfo(BaseModel):
    cycle_id: str
    stamp: str
    kind: CycleKind
    status: CycleStatus
    started_at: str | None = None
    finished_at: str | None = None
    n_universe: int | None = None
    n_ready: int | None = None
    n_scored: int | None = None
    n_signals: int | None = None
    n_orders: int | None = None
    reason: str | None = None
    duration_seconds: float | None = Field(
        None, description="Measured compute time of the cycle (wall clock)"
    )


class DatasetStatus(BaseModel):
    dataset: str
    status: DataStatus
    checked_at: str
    symbols: int | None = None
    complete: int | None = None
    missing: int | None = None
    last_timestamp: str | None = None
    expected_timestamp: str | None = None
    lag_seconds: float | None = None
    added_rows: int | None = None
    conflicts: int | None = None
    errors: list[str] = []
    missing_symbols: list[str] = []


class SessionInfoOut(BaseModel):
    session_id: str
    mode: SessionMode
    created_at: str
    start_hour: str
    chain_anchor: str
    trend_start: str
    initial_capital: float
    strategy_id: str


class SystemStatus(BaseModel):
    state: AppState
    reason: str | None = None
    updated_at: str | None = None
    heartbeat_at: str | None = None
    heartbeat_age_seconds: float | None = None
    next_cycle_at: str | None = None
    last_cycle: CycleInfo | None = None
    cycles_completed: int
    cycles_failed: int
    catch_up_cycles: int
    halted: bool
    session: SessionInfoOut | None = None
    schema_version: int
    clock: str
    scheduler_running: bool = Field(
        description="True when this API process runs the hourly scheduler (writer); "
        "false when it only serves a database read-only (e.g. a replay)"
    )
    paper_trading_only: bool = True
    datasets: list[DatasetStatus] = []


class EventOut(BaseModel):
    event_id: int
    at: str
    level: EventLevel
    kind: EventKind
    message: str
    data: dict | list | None = None


# ------------------------------------------------------------------ model
class FeatureOut(BaseModel):
    index: int
    name: str
    group: str


class ModelInfo(BaseModel):
    model_id: str
    model_version: str
    display_name: str
    architecture: str
    architecture_config: dict
    checkpoint_sha256: str
    manifest_sha256: str
    sequence_length: int
    num_features: int
    features: list[FeatureOut]
    feature_pipeline: str
    score: dict
    training: dict
    synthetic: bool
    provenance: dict
    strategy: dict
    shared_code: dict = Field(
        description="SHA-256 (LF-normalised) of each production module the strategy imports"
    )
    inference: dict


# ------------------------------------------------------------------ ranking / signals / universe
class RankingRow(BaseModel):
    position: int
    symbol: str
    score: float
    rank_pct: float | None = None
    return_168h_rank: float | None = None
    persistent_rank: float | None = Field(
        None, description="72 h mean of the hourly cross-sectional rank (persistence)"
    )
    strength: float | None = None
    eligible: bool | None = None
    selection: float | None = Field(
        None, description="Quintile book weight (+ long / - short) of the TCN leg"
    )
    weight: float | None = Field(
        None, description="Blended decision weight (0.5 TCN + 0.5 weekly momentum)"
    )
    side: PositionSide | None = None


class Ranking(BaseModel):
    stamp: str | None
    decided_at: str | None
    rows: list[RankingRow]
    universe_size: int | None = None
    ready: int | None = None
    reason: str | None = None


class RankingPoint(BaseModel):
    stamp: str
    symbol: str
    score: float
    rank_pct: float | None = None
    persistent_rank: float | None = None
    weight: float | None = None


class UniverseRow(BaseModel):
    symbol: str
    reason: str | None = None
    ready: bool | None = None


class Universe(BaseModel):
    stamp: str | None
    day: str | None
    members: int
    ready: int
    rows: list[UniverseRow]
    reasons: dict


class SignalRow(BaseModel):
    symbol: str
    persistent_rank: float | None = None
    strength: float | None = None
    eligible: bool | None = None
    selection: float | None = None
    tcn_weight: float | None = None
    momentum_weight: float | None = None
    weight: float | None = None


class Signals(BaseModel):
    stamp: str | None
    reason: str | None
    longs: int
    shorts: int
    gross: float
    rows: list[SignalRow]


# ------------------------------------------------------------------ portfolio
class PositionRow(BaseModel):
    sleeve: Sleeve
    symbol: str
    weight: float = Field(description="Signed fraction of the sleeve's reference capital")
    notional_usdt: float
    quantity: float | None = None
    mark: float | None = None
    target_weight: float | None = None
    tradable: bool | None = None
    unrealized_pnl_usdt: float | None = None


class PortfolioSummary(BaseModel):
    as_of: str | None
    initial_capital: float
    equity_usdt: float
    cumulative_return: float
    final_days: int
    provisional: bool
    sleeve_a_capital: float
    sleeve_b_capital: float
    sleeve_a_gross: float | None
    sleeve_a_net: float | None
    sleeve_a_cash: float | None
    longs: int | None
    shorts: int | None
    sleeve_b_gross: float | None
    sleeve_b_positions: int
    last_hour_return: float | None
    today_sleeve_a_return: float | None
    funding_complete_last_hour: bool | None
    halted: bool


class TargetRow(BaseModel):
    symbol: str
    target_weight: float
    current_weight: float
    delta: float
    target_usdt: float


class Target(BaseModel):
    row_stamp: str | None
    rows: list[TargetRow]


class ExposurePoint(BaseModel):
    stamp: str
    gross: float
    net: float
    long: float | None = None
    short: float | None = None
    longs: int
    shorts: int
    cash: float
    tracking_error: float | None = None


class Exposure(BaseModel):
    series: list[ExposurePoint]
    by_symbol: list[PositionRow]


class OrderRow(BaseModel):
    order_id: str
    row_stamp: str
    created_at: str
    symbol: str
    side: OrderSide
    status: OrderStatus
    target_weight: float | None = None
    requested_notional: float | None = None
    filled_notional: float | None = None
    fill_price: float | None = None
    alpha: float | None = None
    cost: float | None = None


class TradeRow(BaseModel):
    trade_id: str
    stamp: str
    executed_at: str
    symbol: str
    side: OrderSide
    notional: float
    quantity: float
    price: float
    cost: float
    order_id: str | None = None


# ------------------------------------------------------------------ performance
class Metrics(BaseModel):
    days: int
    min_days_for_ratios: int
    cumulative_return: float | None
    equity: float
    pnl: float
    max_drawdown: float | None
    current_drawdown: float | None
    sharpe: float | None
    sortino: float | None
    volatility_annual: float | None
    mean_daily: float | None
    hit_rate: float | None
    best_day: float | None
    worst_day: float | None


class ReferencePerformance(BaseModel):
    """Historical backtest of the packaged checkpoint (`reference_performance.json`)."""

    label: str
    model_id: str
    checkpoint_sha256: str
    period: str
    days: int
    reference_capital_usdt: float
    accounting: str
    cost_one_way_bps: float
    w_a: float
    w_b: float
    product_cumulative: float
    sleeve_a_cumulative: float
    sleeve_b_cumulative: float
    product_sharpe: float
    sleeve_a_sharpe: float
    sleeve_b_sharpe: float
    product_max_drawdown: float
    sleeve_a_max_drawdown: float
    sleeve_b_max_drawdown: float


class Performance(BaseModel):
    product: Metrics
    sleeve_a: Metrics
    sleeve_b: Metrics
    costs_usdt: float
    funding_usdt: float
    turnover: float
    hours: int
    funding_complete_hours: int
    reference: ReferencePerformance | None = Field(
        description="null when the model package has no historical backtest"
    )


class EquityPoint(BaseModel):
    day: str
    sleeve_a: float
    sleeve_b: float | None
    product: float
    cumulative: float
    equity: float
    drawdown: float
    final: bool


class HourlyPoint(BaseModel):
    stamp: str
    net_return: float
    cumulative: float
    equity_sleeve_a: float


class EquityCurve(BaseModel):
    daily: list[EquityPoint]
    hourly_sleeve_a: list[HourlyPoint]


class DrawdownPoint(BaseModel):
    day: str
    drawdown: float
    peak: float
    cumulative: float


class CostPoint(BaseModel):
    day: str
    cost_usdt: float
    funding_usdt: float
    price_usdt: float
    traded: float


class Costs(BaseModel):
    total_cost_usdt: float
    total_funding_usdt: float
    total_price_usdt: float
    unknown_funding_hours: int
    daily: list[CostPoint]


# ---------------------------------------------------------------- configuration
class AllocationSplit(BaseModel):
    tcn: float = Field(description="share of the capital managed by the TCN sleeve (A), 0..1")
    trend: float = Field(description="share of the capital managed by the TREND sleeve (B), 0..1")
    effective_day: str | None = Field(None, description="first UTC day of this split")


class AllocationChange(BaseModel):
    effective_day: str
    tcn: float
    trend: float
    set_at: str
    source: AllocationSource = Field(
        description="package (default split of the model package) or user"
    )


class AllocationConfig(BaseModel):
    editable: bool = Field(description="false for replay/demo or archived databases")
    initial_capital: float
    default: AllocationSplit = Field(description="split of the approved product (model package)")
    current: AllocationSplit = Field(description="split in force today")
    pending: AllocationSplit | None = Field(
        None, description="split from the next UTC day, if it differs or was set"
    )
    next_effective_day: str = Field(description="UTC day a change made now applies to")
    history: list[AllocationChange]


class AllocationUpdate(BaseModel):
    tcn_share: float = Field(
        ge=0.0, le=1.0, description="share of the capital for the TCN sleeve; TREND gets the rest"
    )
