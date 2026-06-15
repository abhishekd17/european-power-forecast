"""Signal P&L Backtest.

Simulates trading performance if you followed the model's signals.
Computes: total P&L, win rate, Sharpe ratio, maximum drawdown.
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from power_forecast.config import PipelineConfig

logger = logging.getLogger(__name__)


@dataclass
class TradeResult:
    """Result of a single trade."""

    week: str
    product: str
    action: str
    entry_price: float
    exit_price: float
    pnl_per_mwh: float
    position_mw: float
    total_pnl: float
    hours: int
    won: bool


@dataclass
class BacktestSummary:
    """Summary statistics of the signal backtest."""

    total_pnl: float
    n_trades: int
    n_wins: int
    n_losses: int
    win_rate: float
    avg_pnl_per_trade: float
    sharpe_ratio: float
    max_drawdown: float
    max_drawdown_pct: float
    profit_factor: float
    best_trade: float
    worst_trade: float
    avg_holding_hours: float


class SignalBacktester:
    """Backtests trading signals against realised prices."""

    def __init__(self, config: PipelineConfig, position_mw: float = 50.0):
        self.config = config
        self.position_mw = position_mw

    def run_backtest(
        self,
        signals_df: pd.DataFrame,
        actuals_df: pd.DataFrame,
    ) -> tuple[list[TradeResult], BacktestSummary]:
        """Run P&L backtest for all signals.

        Args:
            signals_df: Trading signals with columns [date, product, action, fair_value, market_proxy]
            actuals_df: Actual prices with columns [timestamp, price_eur_mwh]
        """
        actuals_df = actuals_df.copy()
        actuals_df["timestamp"] = pd.to_datetime(actuals_df["timestamp"], utc=True)

        trades = []

        for _, row in signals_df.iterrows():
            if row["action"] == "NEUTRAL":
                continue

            # Determine delivery period
            week_start = pd.Timestamp(row["date"], tz="UTC")
            week_end = week_start + pd.Timedelta(days=7)

            # Get actual realised price for the delivery week
            mask = (actuals_df["timestamp"] >= week_start) & (actuals_df["timestamp"] < week_end)
            week_actuals = actuals_df[mask]["price_eur_mwh"]

            if len(week_actuals) < 24:
                continue

            # Determine if peak or baseload
            if "Peak" in row["product"]:
                local_hours = actuals_df[mask]["timestamp"].dt.tz_convert("Europe/Berlin").dt.hour
                local_dow = actuals_df[mask]["timestamp"].dt.tz_convert("Europe/Berlin").dt.dayofweek
                peak_mask = local_hours.isin(self.config.blocks.peak_hours) & (local_dow < 5)
                realised_price = week_actuals[peak_mask.values].mean()
                hours = int(peak_mask.sum())
            else:
                realised_price = week_actuals.mean()
                hours = len(week_actuals)

            if np.isnan(realised_price):
                continue

            entry_price = row["market_proxy"]

            # P&L depends on direction
            if row["action"] in ["BUY", "STRONG BUY"]:
                pnl_per_mwh = realised_price - entry_price
            else:  # SELL, STRONG SELL
                pnl_per_mwh = entry_price - realised_price

            total_pnl = pnl_per_mwh * self.position_mw * hours

            trades.append(TradeResult(
                week=row["date"],
                product=row["product"],
                action=row["action"],
                entry_price=round(entry_price, 2),
                exit_price=round(realised_price, 2),
                pnl_per_mwh=round(pnl_per_mwh, 2),
                position_mw=self.position_mw,
                total_pnl=round(total_pnl, 0),
                hours=hours,
                won=pnl_per_mwh > 0,
            ))

        summary = self._compute_summary(trades)
        return trades, summary

    def _compute_summary(self, trades: list[TradeResult]) -> BacktestSummary:
        """Compute backtest summary statistics."""
        if not trades:
            return BacktestSummary(
                total_pnl=0, n_trades=0, n_wins=0, n_losses=0,
                win_rate=0, avg_pnl_per_trade=0, sharpe_ratio=0,
                max_drawdown=0, max_drawdown_pct=0, profit_factor=0,
                best_trade=0, worst_trade=0, avg_holding_hours=0,
            )

        pnls = [t.total_pnl for t in trades]
        pnls_per_mwh = [t.pnl_per_mwh for t in trades]
        wins = [t for t in trades if t.won]
        losses = [t for t in trades if not t.won]

        total_pnl = sum(pnls)
        n_trades = len(trades)
        n_wins = len(wins)
        win_rate = n_wins / n_trades if n_trades > 0 else 0

        # Sharpe ratio (annualised assuming weekly trades)
        returns = np.array(pnls_per_mwh)
        sharpe = (returns.mean() / returns.std()) * np.sqrt(52) if returns.std() > 0 else 0

        # Maximum drawdown
        cumulative = np.cumsum(pnls)
        running_max = np.maximum.accumulate(cumulative)
        drawdown = running_max - cumulative
        max_drawdown = drawdown.max() if len(drawdown) > 0 else 0
        max_drawdown_pct = (max_drawdown / max(running_max.max(), 1)) * 100

        # Profit factor
        gross_profit = sum(t.total_pnl for t in wins) if wins else 0
        gross_loss = abs(sum(t.total_pnl for t in losses)) if losses else 1
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

        return BacktestSummary(
            total_pnl=round(total_pnl, 0),
            n_trades=n_trades,
            n_wins=n_wins,
            n_losses=len(losses),
            win_rate=round(win_rate * 100, 1),
            avg_pnl_per_trade=round(total_pnl / n_trades, 0),
            sharpe_ratio=round(sharpe, 2),
            max_drawdown=round(max_drawdown, 0),
            max_drawdown_pct=round(max_drawdown_pct, 1),
            profit_factor=round(profit_factor, 2),
            best_trade=round(max(pnls), 0),
            worst_trade=round(min(pnls), 0),
            avg_holding_hours=round(np.mean([t.hours for t in trades]), 0),
        )

    def trades_to_dataframe(self, trades: list[TradeResult]) -> pd.DataFrame:
        """Convert trades to DataFrame."""
        return pd.DataFrame([
            {
                "week": t.week,
                "product": t.product,
                "action": t.action,
                "entry_price": t.entry_price,
                "exit_price": t.exit_price,
                "pnl_per_mwh": t.pnl_per_mwh,
                "position_mw": t.position_mw,
                "total_pnl": t.total_pnl,
                "hours": t.hours,
                "won": t.won,
            }
            for t in trades
        ])
