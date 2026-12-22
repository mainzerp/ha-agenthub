"""Typed, device-independent facts for optional visual answers."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_FORECAST_PERIODS = 7
_Unit = Annotated[str, Field(pattern=r"^[A-Za-z0-9°²³/%·.-]+$", max_length=16)]


class _VisualModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, allow_inf_nan=False, revalidate_instances="always"
    )


class ForecastPeriod(_VisualModel):
    """One observed forecast period with Home Assistant's original timestamp and values."""

    datetime: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}([T ][0-9:.+Z-]+)?$", max_length=40)
    condition: str = Field(pattern=r"^[a-z][a-z0-9_-]*$", max_length=48)
    temperature: float | None = None
    templow: float | None = None
    precipitation: float | None = None
    wind_speed: float | None = None
    is_daytime: bool | None = None

    @field_validator("datetime")
    @classmethod
    def _valid_datetime(cls, value: str) -> str:
        datetime.fromisoformat(value)
        return value


class WeatherForecast(_VisualModel):
    """Visual forecast data from an executed weather read, with units only when reported."""

    kind: Literal["weather_forecast"]
    entity_id: str = Field(pattern=r"^weather\.[a-z0-9_]+$", max_length=255)
    forecast_type: Literal["daily", "hourly", "twice_daily"]
    periods: tuple[ForecastPeriod, ...] = Field(min_length=1, max_length=MAX_FORECAST_PERIODS)
    temperature_unit: _Unit | None = None
    precipitation_unit: _Unit | None = None
    wind_speed_unit: _Unit | None = None

    @field_validator("periods", mode="before")
    @classmethod
    def _json_periods(cls, value: object) -> object:
        if isinstance(value, list) and len(value) <= MAX_FORECAST_PERIODS:
            return tuple(value)
        return value


def parse_visual_response(value: object) -> WeatherForecast | None:
    """Discard invalid optional data without failing the spoken response."""
    if value is None:
        return None
    try:
        if isinstance(value, Mapping) and not isinstance(value, dict):
            value = dict(value)
        return WeatherForecast.model_validate(value)
    except (ValueError, TypeError, OverflowError):
        return None
