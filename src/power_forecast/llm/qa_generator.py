"""LLM-driven data quality rule generation.

Given a data schema and sample rows, the LLM proposes validation rules
which are then executed programmatically against the dataset.
"""

import logging

import pandas as pd

from power_forecast.config import EnvSettings, PipelineConfig
from power_forecast.llm.client import LLMClient

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a senior data quality engineer specializing in European energy market data.
You validate datasets used for electricity price forecasting and trading.
You understand that:
- Electricity prices can be negative (renewable surplus events)
- Load is never zero for a country-level grid
- Wind/solar generation has physical limits based on installed capacity
- Data comes from ENTSO-E Transparency Platform in CET/CEST timezone
- The German market (DE-LU bidding zone) is the target market
"""

USER_PROMPT_TEMPLATE = """Given the following dataset schema and sample data, propose validation rules.

## Schema
{schema}

## Sample Rows (first 5):
{sample_rows}

## Dataset Statistics:
{statistics}

## Requirements:
Propose 8-12 validation rules as a JSON array. Each rule must have:
- "field": column name to check
- "check": one of ["range", "no_zeros", "min_value", "max_value", "no_nulls", "positive"]
- "params": parameters for the check (e.g., {{"min": 0, "max": 100}})
- "severity": "error" or "warning"
- "rationale": brief explanation of why this check matters for power market data

Focus on domain-specific rules that catch real data quality issues in electricity markets.
Consider: physical limits, market rules, reporting patterns, and cross-field consistency.
"""


class QARuleGenerator:
    """Generates data validation rules using LLM analysis of schema and samples."""

    def __init__(self, config: PipelineConfig, env: EnvSettings):
        self.config = config
        self.client = LLMClient(config, env)

    def generate_rules(self, df: pd.DataFrame) -> list[dict]:
        """Generate validation rules from data schema and samples."""
        logger.info("Generating QA rules via LLM for %d columns", len(df.columns))

        # Prepare schema description
        schema = self._describe_schema(df)
        sample_rows = df.head(5).to_string(index=False)
        statistics = df.describe().to_string()

        user_prompt = USER_PROMPT_TEMPLATE.format(
            schema=schema,
            sample_rows=sample_rows,
            statistics=statistics,
        )

        rules = self.client.generate_json(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=user_prompt,
            max_tokens=self.config.llm.max_tokens_qa,
            temperature=self.config.llm.temperature_qa,
            component="qa_rule_generation",
        )

        if isinstance(rules, list):
            logger.info("LLM proposed %d validation rules", len(rules))
            return self._validate_rules(rules, df)
        else:
            logger.warning("LLM did not return a list. Got: %s", type(rules))
            return []

    def _describe_schema(self, df: pd.DataFrame) -> str:
        """Generate human-readable schema description."""
        lines = []
        for col in df.columns:
            dtype = str(df[col].dtype)
            non_null = df[col].notna().sum()
            total = len(df)
            lines.append(f"- {col}: {dtype} ({non_null}/{total} non-null)")
        return "\n".join(lines)

    def _validate_rules(self, rules: list, df: pd.DataFrame) -> list[dict]:
        """Validate that proposed rules are well-formed and executable."""
        valid_checks = {"range", "no_zeros", "min_value", "max_value", "no_nulls", "positive", "monotonic_increase"}
        validated = []

        for rule in rules:
            if not isinstance(rule, dict):
                continue
            if "field" not in rule or "check" not in rule:
                continue
            if rule["check"] not in valid_checks:
                logger.debug("Skipping unknown check type: %s", rule["check"])
                continue
            if rule.get("severity") not in ("error", "warning"):
                rule["severity"] = "warning"
            if "params" not in rule:
                rule["params"] = {}
            validated.append(rule)

        logger.info("Validated %d/%d proposed rules", len(validated), len(rules))
        return validated
