"""Configuration management using Pydantic + YAML."""

from pathlib import Path

import yaml
from pydantic import BaseModel
from pydantic_settings import BaseSettings


class MarketConfig(BaseModel):
    name: str
    bidding_zone: str
    entsoe_area_code: str
    timezone: str
    currency: str


class DataConfig(BaseModel):
    start_date: str
    end_date: str
    frequency: str
    test_start: str
    test_end: str


class BlocksConfig(BaseModel):
    peak_hours: list[int]
    peak_days: list[str]


class WeatherLocation(BaseModel):
    latitude: float
    longitude: float
    label: str


class WeatherConfig(BaseModel):
    wind_location: WeatherLocation
    solar_location: WeatherLocation
    temperature_location: WeatherLocation


class WalkForwardConfig(BaseModel):
    min_train_days: int
    test_window_days: int
    step_days: int


class LightGBMConfig(BaseModel):
    n_estimators: int
    learning_rate: float
    max_depth: int
    min_child_samples: int
    subsample: float
    colsample_bytree: float
    early_stopping_rounds: int


class ModelsConfig(BaseModel):
    walk_forward: WalkForwardConfig
    lightgbm: LightGBMConfig
    quantiles: list[float]


class TradingConfig(BaseModel):
    strong_buy_threshold: float
    buy_threshold: float
    sell_threshold: float
    strong_sell_threshold: float
    max_uncertainty_ratio: float
    model_degradation_sigma: float
    wind_revision_threshold_mw: int


class QualityConfig(BaseModel):
    max_missing_pct: float
    price_range_min: float
    price_range_max: float
    load_min_mw: float
    load_max_mw: float
    wind_max_mw: float
    solar_max_mw: float


class LLMConfig(BaseModel):
    provider: str
    model: str
    max_tokens_qa: int
    max_tokens_commentary: int
    temperature_qa: float
    temperature_commentary: float
    max_retries: int


class PipelineConfig(BaseModel):
    market: MarketConfig
    data: DataConfig
    blocks: BlocksConfig
    weather: WeatherConfig
    models: ModelsConfig
    trading: TradingConfig
    quality: QualityConfig
    llm: LLMConfig


class EnvSettings(BaseSettings):
    entsoe_api_token: str = ""
    groq_api_key: str = ""
    llm_model: str = "llama-3.1-70b-versatile"
    llm_provider: str = "groq"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


def load_config(config_path: Path | None = None) -> PipelineConfig:
    """Load pipeline configuration from YAML file."""
    if config_path is None:
        config_path = Path(__file__).parent.parent.parent / "configs" / "de_market.yaml"

    with open(config_path) as f:
        raw = yaml.safe_load(f)

    return PipelineConfig(**raw)


def load_env() -> EnvSettings:
    """Load environment variables."""
    return EnvSettings()
