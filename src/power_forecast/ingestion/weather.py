"""Open-Meteo weather data ingestion.

Pulls historical weather data (wind speed, solar radiation, temperature)
for representative German locations.
"""

import logging
from pathlib import Path

import pandas as pd
import requests

from power_forecast.config import PipelineConfig

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent.parent.parent / "data" / "raw"
BASE_URL = "https://archive-api.open-meteo.com/v1/archive"


class WeatherIngestion:
    """Client for pulling historical weather data from Open-Meteo."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.start_date = config.data.start_date
        self.end_date = config.data.end_date
        DATA_DIR.mkdir(parents=True, exist_ok=True)

    def fetch_wind_data(self) -> pd.DataFrame:
        """Fetch wind speed at 100m for North Germany (wind farm proxy)."""
        cache_path = DATA_DIR / "weather_wind.parquet"
        if cache_path.exists():
            logger.info("Loading cached wind weather data from %s", cache_path)
            return pd.read_parquet(cache_path)

        loc = self.config.weather.wind_location
        logger.info("Fetching wind data for %s", loc.label)

        params = {
            "latitude": loc.latitude,
            "longitude": loc.longitude,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "hourly": "wind_speed_100m,wind_direction_100m",
            "timezone": "UTC",
        }

        data = self._fetch_hourly(params)
        df = pd.DataFrame({
            "timestamp": pd.to_datetime(data["time"], utc=True),
            "wind_speed_100m": data["wind_speed_100m"],
            "wind_direction_100m": data.get("wind_direction_100m"),
        })

        df.to_parquet(cache_path, index=False)
        logger.info("Saved %d wind records to %s", len(df), cache_path)
        return df

    def fetch_solar_data(self) -> pd.DataFrame:
        """Fetch solar radiation for South Germany (solar farm proxy)."""
        cache_path = DATA_DIR / "weather_solar.parquet"
        if cache_path.exists():
            logger.info("Loading cached solar weather data from %s", cache_path)
            return pd.read_parquet(cache_path)

        loc = self.config.weather.solar_location
        logger.info("Fetching solar data for %s", loc.label)

        params = {
            "latitude": loc.latitude,
            "longitude": loc.longitude,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "hourly": "shortwave_radiation,direct_normal_irradiance",
            "timezone": "UTC",
        }

        data = self._fetch_hourly(params)
        df = pd.DataFrame({
            "timestamp": pd.to_datetime(data["time"], utc=True),
            "solar_radiation_wm2": data["shortwave_radiation"],
            "direct_normal_irradiance_wm2": data.get("direct_normal_irradiance"),
        })

        df.to_parquet(cache_path, index=False)
        logger.info("Saved %d solar records to %s", len(df), cache_path)
        return df

    def fetch_temperature_data(self) -> pd.DataFrame:
        """Fetch temperature for Central Germany (demand proxy)."""
        cache_path = DATA_DIR / "weather_temperature.parquet"
        if cache_path.exists():
            logger.info("Loading cached temperature data from %s", cache_path)
            return pd.read_parquet(cache_path)

        loc = self.config.weather.temperature_location
        logger.info("Fetching temperature data for %s", loc.label)

        params = {
            "latitude": loc.latitude,
            "longitude": loc.longitude,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "hourly": "temperature_2m,relative_humidity_2m",
            "timezone": "UTC",
        }

        data = self._fetch_hourly(params)
        df = pd.DataFrame({
            "timestamp": pd.to_datetime(data["time"], utc=True),
            "temperature_2m": data["temperature_2m"],
            "humidity_2m": data.get("relative_humidity_2m"),
        })

        df.to_parquet(cache_path, index=False)
        logger.info("Saved %d temperature records to %s", len(df), cache_path)
        return df

    def fetch_all(self) -> pd.DataFrame:
        """Fetch all weather data and merge into a single DataFrame."""
        cache_path = DATA_DIR / "weather_all.parquet"
        if cache_path.exists():
            logger.info("Loading cached combined weather data from %s", cache_path)
            return pd.read_parquet(cache_path)

        wind = self.fetch_wind_data()
        solar = self.fetch_solar_data()
        temp = self.fetch_temperature_data()

        df = wind.merge(solar, on="timestamp", how="outer")
        df = df.merge(temp, on="timestamp", how="outer")
        df = df.sort_values("timestamp").reset_index(drop=True)

        df.to_parquet(cache_path, index=False)
        logger.info("Combined weather dataset: %d rows", len(df))
        return df

    def _fetch_hourly(self, params: dict) -> dict:
        """Make API request to Open-Meteo archive endpoint."""
        response = requests.get(BASE_URL, params=params, timeout=60)
        response.raise_for_status()
        data = response.json()

        if "hourly" not in data:
            raise ValueError(f"No hourly data in response: {data.get('reason', 'unknown error')}")

        return data["hourly"]
