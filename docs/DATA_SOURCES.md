# Data Source Documentation

## Source 1: ENTSO-E Transparency Platform

**Base URL:** `https://web-api.tp.entsoe.eu/api`

**Authentication:** Security token (requested via transparency@entsoe.eu)

**Bidding Zone:** DE-LU (Germany + Luxembourg), Area Code: `10Y1001A1001A82H`

### Endpoints Used:

| Data | Document Type | Process Type | Parameters |
|------|--------------|-------------|-----------|
| Day-Ahead Prices | A44 | - | `in_Domain=10Y1001A1001A82H` |
| Actual Total Load | A65 | A16 | `outBiddingZone_Domain=10Y1001A1001A82H` |
| Generation by Type (Wind/Solar) | A75 | A16 | `in_Domain=10Y1001A1001A82H` |
| Wind/Solar DA Forecast | A69 | A01 | `in_Domain=10Y1001A1001A82H` |

**Rate Limits:** ~400 requests/day. Data pulled in monthly chunks to stay within limits.

**Data Format:** XML (parsed by `entsoe-py` Python library)

**Granularity:** 
- Prices: Hourly
- Load: 15-minute (aggregated to hourly mean)
- Generation: 15-minute (aggregated to hourly mean)
- Forecasts: Hourly

**Example Request (Day-Ahead Prices):**
```
GET https://web-api.tp.entsoe.eu/api?
    documentType=A44
    &in_Domain=10Y1001A1001A82H
    &out_Domain=10Y1001A1001A82H
    &periodStart=202401010000
    &periodEnd=202401080000
    &securityToken={TOKEN}
```

---

## Source 2: Open-Meteo Archive API

**Base URL:** `https://archive-api.open-meteo.com/v1/archive`

**Authentication:** None required (free, public API)

**Documentation:** https://open-meteo.com/en/docs/historical-weather-api

**Rate Limits:** None (fair use)

### Endpoints Used:

| Variable | Location | Latitude | Longitude | Purpose |
|----------|----------|----------|-----------|---------|
| `wind_speed_100m` | North Germany | 54.0 | 10.0 | Wind turbine output proxy |
| `wind_direction_100m` | North Germany | 54.0 | 10.0 | Wind direction analysis |
| `shortwave_radiation` | South Germany | 48.5 | 11.0 | Solar PV output proxy |
| `direct_normal_irradiance` | South Germany | 48.5 | 11.0 | Solar panel efficiency |
| `temperature_2m` | Central Germany | 51.0 | 10.0 | Heating/cooling demand proxy |
| `relative_humidity_2m` | Central Germany | 51.0 | 10.0 | Supplementary weather |

**Example Request (Wind Speed):**
```
GET https://archive-api.open-meteo.com/v1/archive?
    latitude=54.0
    &longitude=10.0
    &start_date=2022-01-01
    &end_date=2024-12-31
    &hourly=wind_speed_100m,wind_direction_100m
    &timezone=UTC
```

**Data Format:** JSON

**Granularity:** Hourly

---

## Source 3: Python `holidays` Library

**Package:** `holidays` (PyPI)

**Usage:** German federal public holidays for calendar features

**Documentation:** https://pypi.org/project/holidays/

**No API call** — computed locally from the library.

---

## Data Coverage Summary

| Source | Period | Records | Coverage |
|--------|--------|---------|----------|
| ENTSO-E DA Prices | 2022-01-01 to 2024-12-31 | 26,281 | 100% |
| ENTSO-E Load | 2022-01-01 to 2024-12-31 | 26,280 | 99.99% |
| ENTSO-E Wind/Solar | 2022-01-01 to 2024-12-31 | 26,280 | 99.99% |
| ENTSO-E Forecasts | 2022-11-01 to 2024-12-31* | 26,280 | partial** |
| Open-Meteo Weather | 2022-01-01 to 2024-12-31 | 26,304 | 100% |

*Forecast data returned 503 errors for Jan-Oct 2022 (server-side issue). Available from Nov 2022 onwards.

**Missing months filled with actual generation as fallback (documented in code).
