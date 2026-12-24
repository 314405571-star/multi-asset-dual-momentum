"""Multi-asset dual momentum with a volatility target."""

from .model import (
    DEFAULT_CONFIG,
    AssetMetrics,
    Config,
    build_portfolio,
    canary,
    compute_metrics,
    trend_quality,
)

__all__ = ["DEFAULT_CONFIG", "AssetMetrics", "Config", "build_portfolio",
           "canary", "compute_metrics", "trend_quality"]
