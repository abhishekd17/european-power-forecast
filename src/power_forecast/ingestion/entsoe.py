"""ENTSO-E Transparency Platform data ingestion.

Pulls Day-Ahead prices, load, wind/solar generation, and forecasts
for the DE-LU bidding zone.
"""

import logging
from pathlib import Path

import pandas as pd
from entsoe import EntsoePandasClient

from power_forecast.config import EnvSettings, PipelineConfig

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent.parent.parent / "data" / "raw"


class EntsoeIngestion:
    """Client for pulling data from ENTSO-E Transparency Platform."""

    def __init__(self, config: PipelineConfig, env: EnvSettings):
        self.config = config
        self.client = EntsoePandasClient(api_key=env.entsoe_api_token)
        self.area_code = config.market.entsoe_area_code
        self.tz = config.market.timezone
        self.start = pd.Timestamp(config.data.start_date, tz=self.tz)
        self.end = pd.Timestamp(config.data.end_date, tz=self.tz)
        DATA_DIR.mkdir(parents=True, exist_ok=True)

    def fetch_day_ahead_prices(self) -> pd.DataFrame:
        """Fetch hourly Day-Ahead auction prices."""
        cache_path = DATA_DIR / "entsoe_da_prices.parquet"
        if cache_path.exists():
            logger.info("Loading cached DA prices from %s", cache_path)
            return pd.read_parquet(cache_path)

        logger.info("Fetching DA prices from ENTSO-E (%s to %s)", self.start, self.end)
        prices = self._fetch_in_chunks(self._fetch_prices_chunk)

        df = prices.to_frame(name="price_eur_mwh").reset_index()
        df.columns = ["timestamp", "price_eur_mwh"]
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.sort_values("timestamp").drop_duplicates(subset="timestamp", keep="last")
        df.to_parquet(cache_path, index=False)
        logger.info("Saved %d price records to %s", len(df), cache_path)
        return df

    def fetch_actual_load(self) -> pd.DataFrame:
        """Fetch actual total load (aggregated to hourly)."""
        cache_path = DATA_DIR / "entsoe_load.parquet"
        if cache_path.exists():
            logger.info("Loading cached load data from %s", cache_path)
            return pd.read_parquet(cache_path)

        logger.info("Fetching actual load from ENTSO-E")
        load = self._fetch_in_chunks(self._fetch_load_chunk)

        if isinstance(load, pd.DataFrame):
            # Take first column or 'Actual Load' if available
            if "Actual Load" in load.columns:
                df = load[["Actual Load"]].copy()
                df.columns = ["load_mw"]
            else:
                df = load.iloc[:, 0].to_frame(name="load_mw")
            df = df.reset_index()
            df.columns = ["timestamp", "load_mw"]
        else:
            df = load.to_frame(name="load_mw").reset_index()
            df.columns = ["timestamp", "load_mw"]
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        # Aggregate 15-min to hourly
        df = df.set_index("timestamp").resample("h").mean().reset_index()
        df = df.dropna(subset=["load_mw"])
        df.to_parquet(cache_path, index=False)
        logger.info("Saved %d load records to %s", len(df), cache_path)
        return df

    def fetch_wind_solar_generation(self) -> pd.DataFrame:
        """Fetch actual wind and solar generation (aggregated to hourly)."""
        cache_path = DATA_DIR / "entsoe_wind_solar.parquet"
        if cache_path.exists():
            logger.info("Loading cached wind/solar data from %s", cache_path)
            return pd.read_parquet(cache_path)

        logger.info("Fetching wind/solar generation from ENTSO-E")
        gen = self._fetch_in_chunks(self._fetch_generation_chunk)

        # Extract wind and solar columns
        wind_cols = [c for c in gen.columns if "Wind" in str(c)]
        solar_cols = [c for c in gen.columns if "Solar" in str(c)]

        df = pd.DataFrame(index=gen.index)
        df["wind_mw"] = gen[wind_cols].sum(axis=1) if wind_cols else 0
        df["solar_mw"] = gen[solar_cols].sum(axis=1) if solar_cols else 0

        df = df.reset_index()
        df.columns = ["timestamp", "wind_mw", "solar_mw"]
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        # Aggregate 15-min to hourly
        df = df.set_index("timestamp").resample("h").mean().reset_index()
        df.to_parquet(cache_path, index=False)
        logger.info("Saved %d wind/solar records to %s", len(df), cache_path)
        return df

    def fetch_wind_solar_forecast(self) -> pd.DataFrame:
        """Fetch Day-Ahead wind and solar generation forecasts."""
        cache_path = DATA_DIR / "entsoe_renewables_forecast.parquet"
        if cache_path.exists():
            logger.info("Loading cached renewables forecast from %s", cache_path)
            return pd.read_parquet(cache_path)

        logger.info("Fetching wind/solar DA forecasts from ENTSO-E")
        try:
            forecast = self._fetch_in_chunks(self._fetch_renewables_forecast_chunk)
        except ValueError:
            logger.warning("Could not fetch any renewable forecasts. Returning empty DataFrame.")
            return pd.DataFrame(columns=["timestamp", "wind_forecast_mw", "solar_forecast_mw"])

        if isinstance(forecast, pd.DataFrame):
            wind_cols = [c for c in forecast.columns if "Wind" in str(c)]
            solar_cols = [c for c in forecast.columns if "Solar" in str(c)]
            df = pd.DataFrame(index=forecast.index)
            df["wind_forecast_mw"] = forecast[wind_cols].sum(axis=1) if wind_cols else 0
            df["solar_forecast_mw"] = forecast[solar_cols].sum(axis=1) if solar_cols else 0
        else:
            df = forecast.to_frame(name="wind_forecast_mw")
            df["solar_forecast_mw"] = 0

        df = df.reset_index()
        df.columns = ["timestamp", "wind_forecast_mw", "solar_forecast_mw"]
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.set_index("timestamp").resample("h").mean().reset_index()
        df.to_parquet(cache_path, index=False)
        logger.info("Saved %d forecast records to %s", len(df), cache_path)
        return df

    def fetch_cross_border_flows(self) -> pd.DataFrame:
        """Fetch net cross-border physical flows (net imports)."""
        cache_path = DATA_DIR / "entsoe_cross_border.parquet"
        if cache_path.exists():
            logger.info("Loading cached cross-border flows from %s", cache_path)
            return pd.read_parquet(cache_path)

        logger.info("Fetching cross-border flows from ENTSO-E")
        try:
            flows = self._fetch_in_chunks(self._fetch_crossborder_chunk)
            if isinstance(flows, pd.DataFrame):
                df = flows.sum(axis=1).to_frame(name="net_imports_mw").reset_index()
            else:
                df = flows.to_frame(name="net_imports_mw").reset_index()
            df.columns = ["timestamp", "net_imports_mw"]
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            df = df.set_index("timestamp").resample("h").mean().reset_index()
            df.to_parquet(cache_path, index=False)
            logger.info("Saved %d cross-border records to %s", len(df), cache_path)
            return df
        except Exception as e:
            logger.warning("Could not fetch cross-border flows: %s. Skipping.", e)
            return pd.DataFrame(columns=["timestamp", "net_imports_mw"])

    def fetch_all(self) -> pd.DataFrame:
        """Fetch all datasets and merge into a single DataFrame."""
        cache_path = Path(__file__).parent.parent.parent.parent / "data" / "processed" / "master_dataset.parquet"
        if cache_path.exists():
            logger.info("Loading cached master dataset from %s", cache_path)
            return pd.read_parquet(cache_path)

        prices = self.fetch_day_ahead_prices()
        load = self.fetch_actual_load()
        wind_solar = self.fetch_wind_solar_generation()
        forecasts = self.fetch_wind_solar_forecast()
        flows = self.fetch_cross_border_flows()

        # Merge all on timestamp
        df = prices.copy()
        for other in [load, wind_solar, forecasts, flows]:
            if not other.empty:
                df = df.merge(other, on="timestamp", how="left")

        df = df.sort_values("timestamp").reset_index(drop=True)

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, index=False)
        logger.info("Master dataset: %d rows, %d columns", len(df), len(df.columns))
        return df

    def _fetch_in_chunks(self, fetch_fn) -> pd.Series | pd.DataFrame:
        """Fetch data in monthly chunks to respect API rate limits."""
        chunks = []
        current = self.start
        while current < self.end:
            chunk_end = min(current + pd.DateOffset(months=1), self.end)
            try:
                chunk = fetch_fn(current, chunk_end)
                chunks.append(chunk)
                logger.debug("Fetched chunk %s to %s", current, chunk_end)
            except Exception as e:
                logger.warning("Failed to fetch chunk %s to %s: %s", current, chunk_end, e)
            current = chunk_end
        if not chunks:
            raise ValueError("No data fetched from ENTSO-E")
        return pd.concat(chunks)

    def _fetch_prices_chunk(self, start, end):
        return self.client.query_day_ahead_prices(self.area_code, start=start, end=end)

    def _fetch_load_chunk(self, start, end):
        return self.client.query_load(self.area_code, start=start, end=end)

    def _fetch_generation_chunk(self, start, end):
        return self.client.query_generation(self.area_code, start=start, end=end)

    def _fetch_renewables_forecast_chunk(self, start, end):
        return self.client.query_wind_and_solar_forecast(self.area_code, start=start, end=end)

    def _fetch_crossborder_chunk(self, start, end):
        return self.client.query_crossborder_flows(self.area_code, start=start, end=end)
