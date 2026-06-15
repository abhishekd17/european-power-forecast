"""LLM client wrapper with logging and retry logic."""

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from groq import Groq

from power_forecast.config import EnvSettings, PipelineConfig

logger = logging.getLogger(__name__)

LOG_DIR = Path(__file__).parent.parent.parent.parent / "outputs" / "llm_logs"


class LLMClient:
    """Wrapper around Groq API with logging and error handling."""

    def __init__(self, config: PipelineConfig, env: EnvSettings):
        self.config = config.llm
        self.client = Groq(api_key=env.groq_api_key)
        LOG_DIR.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
        component: str = "generic",
    ) -> str:
        """Make an LLM API call with logging and retry."""
        max_tokens = max_tokens or self.config.max_tokens_commentary
        temperature = temperature or self.config.temperature_commentary

        log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "component": component,
            "model": self.config.model,
            "input": {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
            "output": None,
            "error": None,
            "latency_ms": None,
            "usage": None,
        }

        for attempt in range(self.config.max_retries):
            try:
                start_time = time.time()

                response = self.client.chat.completions.create(
                    model=self.config.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    max_tokens=max_tokens,
                    temperature=temperature,
                )

                latency = (time.time() - start_time) * 1000
                output = response.choices[0].message.content

                log_entry["output"] = output
                log_entry["latency_ms"] = round(latency, 1)
                log_entry["usage"] = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                }

                self._save_log(log_entry, component)
                logger.info(
                    "LLM call [%s]: %d tokens in %.0fms",
                    component, response.usage.total_tokens, latency,
                )
                return output

            except Exception as e:
                logger.warning("LLM attempt %d failed: %s", attempt + 1, e)
                log_entry["error"] = str(e)
                if attempt == self.config.max_retries - 1:
                    self._save_log(log_entry, component)
                    raise
                time.sleep(2 ** attempt)  # Exponential backoff

        return ""

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
        component: str = "generic",
    ) -> list | dict:
        """Generate and parse JSON response from LLM."""
        response = self.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt + "\n\nRespond ONLY with valid JSON. No markdown, no explanation.",
            max_tokens=max_tokens,
            temperature=temperature,
            component=component,
        )

        # Clean response (remove markdown code blocks if present)
        cleaned = response.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        if cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            logger.error("Failed to parse LLM JSON response: %s", e)
            logger.debug("Raw response: %s", response)
            return []

    def _save_log(self, log_entry: dict, component: str):
        """Save interaction log to file."""
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        log_path = LOG_DIR / f"{component}_{date_str}.json"

        # Append to existing log file
        logs = []
        if log_path.exists():
            with open(log_path) as f:
                try:
                    logs = json.load(f)
                except json.JSONDecodeError:
                    logs = []

        logs.append(log_entry)
        with open(log_path, "w") as f:
            json.dump(logs, f, indent=2, default=str)
