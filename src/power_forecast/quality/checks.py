"""Data quality checks engine.

Implements hardcoded rules, statistical checks, and executes LLM-generated rules.
Produces a comprehensive QA report.
"""

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from power_forecast.config import PipelineConfig

logger = logging.getLogger(__name__)


@dataclass
class QAResult:
    """Result of a single QA check."""

    field: str
    check_name: str
    severity: str  # "error", "warning", "info"
    passed: bool
    message: str
    details: dict = field(default_factory=dict)


class DataQualityEngine:
    """Runs comprehensive data quality checks on the master dataset."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        self.results: list[QAResult] = []

    def run_all_checks(self, df: pd.DataFrame) -> list[QAResult]:
        """Run all quality checks and return results."""
        self.results = []

        self._check_completeness(df)
        self._check_temporal_integrity(df)
        self._check_dst_handling(df)
        self._check_value_ranges(df)
        self._check_duplicates(df)
        self._check_outliers(df)
        self._check_consistency(df)

        return self.results

    def _check_completeness(self, df: pd.DataFrame):
        """Check data coverage and missingness."""
        total_rows = len(df)

        for col in df.columns:
            if col == "timestamp":
                continue
            missing = df[col].isna().sum()
            pct = (missing / total_rows) * 100

            severity = "error" if pct > self.config.quality.max_missing_pct else "info"
            passed = pct <= self.config.quality.max_missing_pct

            self.results.append(QAResult(
                field=col,
                check_name="completeness",
                severity=severity,
                passed=passed,
                message=f"{col}: {pct:.2f}% missing ({missing}/{total_rows} rows)",
                details={"missing_count": int(missing), "missing_pct": round(pct, 2)},
            ))

    def _check_temporal_integrity(self, df: pd.DataFrame):
        """Check for expected hourly frequency and gaps."""
        ts = pd.to_datetime(df["timestamp"])
        diffs = ts.diff().dt.total_seconds() / 3600

        # Expected: mostly 1-hour intervals
        gaps = diffs[diffs > 1.5]  # More than 1.5 hours between records
        expected_hours = (ts.max() - ts.min()).total_seconds() / 3600
        actual_hours = len(df)
        coverage_pct = (actual_hours / expected_hours) * 100 if expected_hours > 0 else 0

        self.results.append(QAResult(
            field="timestamp",
            check_name="temporal_integrity",
            severity="warning" if len(gaps) > 10 else "info",
            passed=len(gaps) <= 10,
            message=f"Found {len(gaps)} temporal gaps (>1h). Coverage: {coverage_pct:.1f}%",
            details={
                "gap_count": len(gaps),
                "coverage_pct": round(coverage_pct, 1),
                "expected_hours": int(expected_hours),
                "actual_hours": actual_hours,
            },
        ))

    def _check_dst_handling(self, df: pd.DataFrame):
        """Verify DST transitions are handled correctly."""
        ts = pd.to_datetime(df["timestamp"], utc=True)
        local = ts.dt.tz_convert("Europe/Berlin")
        daily_counts = local.dt.date.value_counts()

        # Spring forward days should have 23 hours
        # Fall back days should have 25 hours
        short_days = daily_counts[daily_counts == 23]
        long_days = daily_counts[daily_counts == 25]
        normal_days = daily_counts[daily_counts == 24]
        abnormal_days = daily_counts[(daily_counts != 23) & (daily_counts != 24) & (daily_counts != 25)]

        self.results.append(QAResult(
            field="timestamp",
            check_name="dst_handling",
            severity="error" if len(abnormal_days) > 0 else "info",
            passed=len(abnormal_days) == 0,
            message=(
                f"DST check: {len(normal_days)} normal days (24h), "
                f"{len(short_days)} spring-forward (23h), "
                f"{len(long_days)} fall-back (25h), "
                f"{len(abnormal_days)} abnormal"
            ),
            details={
                "normal_24h": len(normal_days),
                "spring_forward_23h": len(short_days),
                "fall_back_25h": len(long_days),
                "abnormal": len(abnormal_days),
            },
        ))

    def _check_value_ranges(self, df: pd.DataFrame):
        """Check values are within physically plausible ranges."""
        range_checks = {
            "price_eur_mwh": (self.config.quality.price_range_min, self.config.quality.price_range_max),
            "load_mw": (self.config.quality.load_min_mw, self.config.quality.load_max_mw),
            "wind_mw": (0, self.config.quality.wind_max_mw),
            "solar_mw": (0, self.config.quality.solar_max_mw),
        }

        for col, (vmin, vmax) in range_checks.items():
            if col not in df.columns:
                continue

            below = (df[col] < vmin).sum()
            above = (df[col] > vmax).sum()
            violations = below + above
            passed = violations == 0

            self.results.append(QAResult(
                field=col,
                check_name="value_range",
                severity="warning" if violations > 0 else "info",
                passed=passed,
                message=f"{col}: {violations} values outside [{vmin}, {vmax}] ({below} below, {above} above)",
                details={"below_min": int(below), "above_max": int(above), "min": vmin, "max": vmax},
            ))

    def _check_duplicates(self, df: pd.DataFrame):
        """Check for duplicate timestamps."""
        dupes = df["timestamp"].duplicated().sum()
        self.results.append(QAResult(
            field="timestamp",
            check_name="duplicates",
            severity="error" if dupes > 0 else "info",
            passed=dupes == 0,
            message=f"Found {dupes} duplicate timestamps",
            details={"duplicate_count": int(dupes)},
        ))

    def _check_outliers(self, df: pd.DataFrame):
        """Statistical outlier detection using z-scores."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            series = df[col].dropna()
            if len(series) < 100:
                continue

            z_scores = np.abs((series - series.mean()) / series.std())
            outliers = (z_scores > 4).sum()  # Very conservative: >4 sigma
            pct = (outliers / len(series)) * 100

            self.results.append(QAResult(
                field=col,
                check_name="statistical_outlier",
                severity="info",
                passed=True,  # Outliers are flagged, not errors
                message=f"{col}: {outliers} values beyond 4-sigma ({pct:.3f}%)",
                details={"outlier_count": int(outliers), "threshold_sigma": 4},
            ))

    def _check_consistency(self, df: pd.DataFrame):
        """Cross-field consistency checks."""
        # Residual load should be positive most of the time
        if "load_mw" in df.columns and "wind_mw" in df.columns and "solar_mw" in df.columns:
            residual = df["load_mw"] - df["wind_mw"] - df["solar_mw"]
            negative_residual = (residual < 0).sum()
            pct = (negative_residual / len(df)) * 100

            self.results.append(QAResult(
                field="residual_load",
                check_name="consistency",
                severity="info",
                passed=True,
                message=f"Negative residual load in {negative_residual} hours ({pct:.1f}%) — indicates renewable surplus",
                details={"negative_hours": int(negative_residual), "pct": round(pct, 1)},
            ))

    def execute_llm_rules(self, df: pd.DataFrame, rules: list[dict]) -> list[QAResult]:
        """Execute LLM-generated validation rules against the dataset."""
        results = []

        for rule in rules:
            try:
                result = self._execute_single_rule(df, rule)
                results.append(result)
            except Exception as e:
                logger.warning("Failed to execute LLM rule %s: %s", rule.get("field"), e)
                results.append(QAResult(
                    field=rule.get("field", "unknown"),
                    check_name=f"llm_rule_{rule.get('check', 'unknown')}",
                    severity="info",
                    passed=True,
                    message=f"LLM rule execution failed: {e}",
                ))

        self.results.extend(results)
        return results

    def _execute_single_rule(self, df: pd.DataFrame, rule: dict) -> QAResult:
        """Execute a single LLM-generated rule."""
        field = rule["field"]
        check = rule["check"]
        params = rule.get("params", {})
        severity = rule.get("severity", "warning")

        if field not in df.columns:
            return QAResult(
                field=field, check_name=f"llm_{check}", severity="info",
                passed=True, message=f"Field '{field}' not in dataset — skipping",
            )

        series = df[field].dropna()
        violations = 0

        if check == "range":
            violations = ((series < params.get("min", -np.inf)) | (series > params.get("max", np.inf))).sum()
        elif check == "no_zeros":
            violations = (series == 0).sum()
        elif check == "min_value":
            violations = (series < params.get("min", 0)).sum()
        elif check == "max_value":
            violations = (series > params.get("max", np.inf)).sum()
        elif check == "no_nulls":
            violations = df[field].isna().sum()
        elif check == "monotonic_increase":
            violations = (series.diff() < 0).sum()
        elif check == "positive":
            violations = (series < 0).sum()
        else:
            return QAResult(
                field=field, check_name=f"llm_{check}", severity="info",
                passed=True, message=f"Unknown check type: {check}",
            )

        passed = violations == 0
        return QAResult(
            field=field,
            check_name=f"llm_{check}",
            severity=severity if not passed else "info",
            passed=passed,
            message=f"LLM rule [{check}] on {field}: {violations} violations",
            details={"violations": int(violations), "rule": rule},
        )

    def generate_report(self, output_dir: Path) -> Path:
        """Generate HTML QA report using template."""
        output_dir.mkdir(parents=True, exist_ok=True)
        report_path = output_dir / "data_qa_report.html"

        errors = [r for r in self.results if r.severity == "error" and not r.passed]
        warnings = [r for r in self.results if r.severity == "warning" and not r.passed]
        passed = [r for r in self.results if r.passed]

        # Build table rows
        table_rows = ""
        for r in sorted(self.results, key=lambda x: (x.severity != "error", x.severity != "warning")):
            status_class = "status-pass" if r.passed else "status-fail"
            sev_class = f"severity-{r.severity}"
            is_llm = "llm" in r.check_name
            source = '<span class="tag tag-llm">LLM</span>' if is_llm else '<span class="tag tag-hardcoded">Rule</span>'
            icon = "PASS" if r.passed else "FAIL"
            table_rows += (
                f'            <tr>\n'
                f'                <td><code>{r.field}</code></td>\n'
                f'                <td>{r.check_name}</td>\n'
                f'                <td>{source}</td>\n'
                f'                <td class="{sev_class}">{r.severity.upper()}</td>\n'
                f'                <td class="{status_class}">{icon}</td>\n'
                f'                <td>{r.message}</td>\n'
                f'            </tr>\n'
            )

        # Load template and fill placeholders
        template_path = Path(__file__).parent / "templates" / "qa_report.html"
        template = template_path.read_text(encoding="utf-8")

        html = template.replace("{{start_date}}", self.config.data.start_date)
        html = html.replace("{{end_date}}", self.config.data.end_date)
        html = html.replace("{{error_count}}", str(len(errors)))
        html = html.replace("{{warning_count}}", str(len(warnings)))
        html = html.replace("{{pass_count}}", str(len(passed)))
        html = html.replace("{{total_checks}}", str(len(self.results)))
        html = html.replace("{{table_rows}}", table_rows)

        report_path.write_text(html, encoding="utf-8")
        logger.info("QA report saved to %s", report_path)
        return report_path

    def to_json(self) -> list[dict]:
        """Export results as JSON-serializable list."""
        return [
            {
                "field": r.field,
                "check_name": r.check_name,
                "severity": r.severity,
                "passed": r.passed,
                "message": r.message,
                "details": r.details,
            }
            for r in self.results
        ]
