"""Two-tier configuration.

Tier 1 — ``AppSettings``: secrets and environment-specific values, loaded
from environment variables / ``.env`` via pydantic-settings.

Tier 2 — ``Parameters``: research and pipeline parameters, loaded from
``config/settings.yaml`` and validated by Pydantic models. Code must never
hard-code a threshold; it must read it from here.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# ----------------------------------------------------------------------
# Tier 1: environment / secrets
# ----------------------------------------------------------------------


class AppSettings(BaseSettings):
    """Environment-driven settings. Values come from env vars or `.env`."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "sqlite:///data/alpha_engine.sqlite3"
    redis_url: str = "redis://localhost:6379/0"

    coingecko_api_key: str = ""
    exchange_id: str = "binance"
    exchange_api_key: str = ""
    exchange_api_secret: str = ""

    telegram_bot_token: str = ""
    telegram_chat_id: str = ""

    # Email reporting (SMTP). Gmail: smtp.gmail.com:465 with an app password.
    smtp_host: str = ""
    smtp_port: int = 465
    smtp_user: str = ""
    smtp_password: str = ""
    email_to: str = ""

    environment: str = "development"
    log_level: str = "INFO"


# ----------------------------------------------------------------------
# Tier 2: research parameters (YAML)
# ----------------------------------------------------------------------


class RetryParams(BaseModel):
    """Retry/backoff policy for external API calls."""

    max_attempts: int = Field(ge=1)
    backoff_base_seconds: float = Field(gt=0)
    backoff_max_seconds: float = Field(gt=0)


class MarketDataParams(BaseModel):
    """Ingestion cadence and depth."""

    timeframes: list[str]
    fetch_limit: int = Field(ge=1, le=1500)
    backfill_days: dict[str, int]
    requests_per_minute: int = Field(ge=1)
    max_price_age_hours: float = Field(default=72.0, gt=0)
    retry: RetryParams


class UniverseParams(BaseModel):
    """Asset inclusion filters. An asset must pass ALL filters."""

    min_market_cap_usd: float = Field(ge=0)
    min_daily_volume_usd: float = Field(ge=0)
    min_listing_age_days: int = Field(ge=0)
    max_rank: int = Field(ge=1)
    quote_currencies: list[str] = Field(min_length=1)
    exclude_stablecoins: bool
    exclude_wrapped: bool
    blacklist: list[str]


class DataQualityParams(BaseModel):
    """Thresholds for the data-quality validators."""

    max_gap_bars: int = Field(ge=0)
    max_abs_log_return: float = Field(gt=0)
    staleness_intervals: int = Field(ge=1)
    enforce_ohlc_invariants: bool


class DatabaseParams(BaseModel):
    """Database write tuning."""

    upsert_chunk_size: int = Field(ge=1)


class BacktestParams(BaseModel):
    """Simulation costs, sizing, and constraints."""

    initial_capital_usd: float = Field(gt=0)
    fee_bps_per_side: float = Field(ge=0)
    slippage_bps: float = Field(ge=0)
    short_funding_bps_per_day: float = Field(default=3.0, ge=0)
    risk_per_trade_fraction: float = Field(gt=0, le=0.1)
    max_position_fraction: float = Field(gt=0, le=1.0)
    max_holding_bars: int = Field(ge=1)
    annualization_days: int = Field(ge=1)


class WalkforwardParams(BaseModel):
    """Walk-forward validation window sizes (in bars)."""

    train_bars: int = Field(ge=1)
    test_bars: int = Field(ge=1)
    step_bars: int = Field(ge=1)


class TrendFactorParams(BaseModel):
    """SMA structure periods for the trend factor."""

    sma_short: int = Field(ge=2)
    sma_mid: int = Field(ge=2)
    sma_long: int = Field(ge=2)


class MomentumFactorParams(BaseModel):
    """Horizons and vol window for risk-adjusted momentum."""

    horizons: list[int]
    vol_lookback: int = Field(ge=2)


class VolumeFactorParams(BaseModel):
    """Participation windows for the volume factor."""

    short_window: int = Field(ge=1)
    long_window: int = Field(ge=2)


class VolatilityFactorParams(BaseModel):
    """Realized-volatility settings."""

    lookback: int = Field(ge=2)
    annualization_days: int = Field(ge=1)


class LiquidityFactorParams(BaseModel):
    """Dollar-volume window for the liquidity factor."""

    window: int = Field(ge=1)


class FactorsParams(BaseModel):
    """All factor configurations."""

    trend: TrendFactorParams
    momentum: MomentumFactorParams
    volume: VolumeFactorParams
    volatility: VolatilityFactorParams
    liquidity: LiquidityFactorParams


class PegScreenParams(BaseModel):
    """Behavioural detection of pegged assets (stablecoins, tokenized fiat)."""

    enabled: bool
    lookback_bars: int = Field(ge=2)
    max_annualized_vol: float = Field(gt=0)
    peg_band_fraction: float = Field(gt=0, lt=1)
    min_bars_within_band: float = Field(gt=0, le=1)


class ScoringParams(BaseModel):
    """Universe-scan settings and composite weights."""

    timeframe: str
    min_history_bars: int = Field(ge=1)
    weights: dict[str, float]

    @field_validator("weights")
    @classmethod
    def _positive_weights(cls, v: dict[str, float]) -> dict[str, float]:
        if not v or any(w <= 0 for w in v.values()):
            raise ValueError("all factor weights must be positive")
        return v


class RegimeParams(BaseModel):
    """BTC regime classification settings."""

    symbol: str
    sma_fast: int = Field(ge=2)
    sma_slow: int = Field(ge=2)

    @model_validator(mode="after")
    def _fast_before_slow(self) -> RegimeParams:
        if self.sma_fast >= self.sma_slow:
            raise ValueError("sma_fast must be < sma_slow")
        return self


class SignalParams(BaseModel):
    """Signal qualification and trade-card construction."""

    warning: str = ""
    top_n: int = Field(ge=1)
    min_composite: dict[str, float]
    atr_period: int = Field(ge=2)
    stop_atr_mult: float = Field(gt=0)
    target_risk_reward: float = Field(gt=0)
    regime_confidence_mult: dict[str, float]
    expected_holding_bars: int = Field(ge=1)
    watchlist_enabled: bool = True
    watchlist_top_n: int = Field(default=5, ge=1)
    watchlist_min_composite: float = Field(default=70.0, ge=0, le=100)
    watchlist_near_miss_margin: float = Field(default=15.0, ge=0, le=100)

    @field_validator("min_composite", "regime_confidence_mult")
    @classmethod
    def _all_regimes_present(cls, v: dict[str, float]) -> dict[str, float]:
        missing = {"bull", "neutral", "bear"} - set(v)
        if missing:
            raise ValueError(f"missing regime keys: {missing}")
        return v


class ShortParams(BaseModel):
    """Short selling, on paper only.

    ``min_score`` works like ``signals.min_composite``: the lowest short
    score that qualifies in each regime, where above 100 means "never".
    """

    enabled: bool = False
    warning: str = "Not for real money."
    top_n: int = Field(default=5, ge=1)
    min_score: dict[str, float] = Field(
        default_factory=lambda: {"bull": 101.0, "neutral": 80.0, "bear": 70.0}
    )
    shared_factors: list[str] = Field(default_factory=lambda: ["liquidity"])

    @field_validator("min_score")
    @classmethod
    def _all_regimes_present(cls, v: dict[str, float]) -> dict[str, float]:
        missing = {"bull", "neutral", "bear"} - set(v)
        if missing:
            raise ValueError(f"missing regime keys: {missing}")
        return v


class BinanceParams(BaseModel):
    """Binance's own prices, shown with every recommendation. Read only.

    Uses public addresses that need no account and no key, so nothing here can
    see or touch anybody's money.
    """

    enabled: bool = False
    spot_url: str = "https://data-api.binance.vision"
    futures_url: str = "https://fapi.binance.com"
    quote: str = "USDT"
    timeout_seconds: float = Field(default=10.0, gt=0)
    unit_prefixes: dict[str, int] = Field(
        default_factory=lambda: {
            "1000": 1_000, "10000": 10_000, "1000000": 1_000_000, "1M": 1_000_000,
        }
    )
    max_price_gap: float = Field(default=0.05, gt=0, lt=1)
    default_funding_hours: float = Field(default=8.0, gt=0)
    maintenance_margin: float = Field(default=0.05, gt=0, lt=1)
    stop_buffer: float = Field(default=1.5, ge=1.1)


class LiquidityGateParams(BaseModel):
    """Hard capacity constraints — distinct from the liquidity factor."""

    enabled: bool
    lookback_bars: int = Field(ge=1)
    min_adv_usd: float = Field(ge=0)
    max_participation_fraction: float = Field(gt=0, le=1.0)


class ConcentrationParams(BaseModel):
    """Portfolio-level correlation limits."""

    enabled: bool
    lookback_bars: int = Field(ge=2)
    max_pairwise_correlation: float = Field(gt=0, le=1.0)
    max_average_correlation: float = Field(gt=0, le=1.0)


class DataGateParams(BaseModel):
    """Exclusion of series carrying unresolved quality flags."""

    enabled: bool
    lookback_bars: int = Field(ge=1)
    max_outlier_bars: int = Field(ge=0)


class RiskParams(BaseModel):
    """Portfolio-level risk limits for the paper-trading ledger."""

    paper_capital_usd: float = Field(gt=0)
    risk_per_trade_fraction: float = Field(gt=0, le=0.1)
    max_position_fraction: float = Field(gt=0, le=1.0)
    max_concurrent_positions: int = Field(ge=1)
    max_total_exposure_fraction: float = Field(gt=0, le=1.0)
    max_holding_bars: int = Field(ge=1)
    max_pending_hours: int = Field(default=48, ge=1)


class DisplayParams(BaseModel):
    """How times are shown to a person. Everything is stored in UTC."""

    timezone: str = "UTC"
    label: str = "UTC"

    @field_validator("timezone")
    @classmethod
    def _known_timezone(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"unknown timezone '{v}'") from exc
        return v


class Parameters(BaseModel):
    """Root of all YAML-defined research parameters."""

    market_data: MarketDataParams
    universe: UniverseParams
    data_quality: DataQualityParams
    database: DatabaseParams
    backtest: BacktestParams
    walkforward: WalkforwardParams
    factors: FactorsParams
    peg_screen: PegScreenParams
    scoring: ScoringParams
    regime: RegimeParams
    signals: SignalParams
    shorts: ShortParams = Field(default_factory=ShortParams)
    binance: BinanceParams = Field(default_factory=BinanceParams)
    liquidity_gate: LiquidityGateParams
    concentration: ConcentrationParams
    data_gate: DataGateParams
    risk: RiskParams
    display: DisplayParams = Field(default_factory=DisplayParams)
    strategies: dict[str, dict] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _shared_factors_exist(self) -> Parameters:
        """A misspelt factor would silently be turned over instead of kept."""
        unknown = set(self.shorts.shared_factors) - set(self.scoring.weights)
        if unknown:
            raise ValueError(f"shorts.shared_factors: unknown factor {sorted(unknown)}")
        return self


def _default_yaml_path() -> Path:
    """Locate config/settings.yaml relative to the repo root."""
    return Path(__file__).resolve().parents[2] / "config" / "settings.yaml"


def load_parameters(path: Path | None = None) -> Parameters:
    """Load and validate parameters from a YAML file.

    Args:
        path: Optional explicit path; defaults to ``config/settings.yaml``.

    Returns:
        Validated :class:`Parameters` instance.
    """
    yaml_path = path or _default_yaml_path()
    with open(yaml_path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return Parameters.model_validate(raw)


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Singleton accessor for environment settings."""
    return AppSettings()


@lru_cache(maxsize=1)
def get_parameters() -> Parameters:
    """Singleton accessor for YAML parameters."""
    return load_parameters()
