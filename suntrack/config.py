"""Load and validate config.yaml, with sensible defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "config.yaml"


@dataclass
class CameraConfig:
    source: Any = 0
    warmup_frames: int = 5


@dataclass
class LocationConfig:
    latitude: float = 37.7749
    longitude: float = -122.4194
    timezone: str = "America/Los_Angeles"
    start_offset_min: int = 20
    end_offset_min: int = -20


@dataclass
class CaptureConfig:
    interval_min: float = 3
    data_dir: str = "data"


@dataclass
class AnalysisConfig:
    max_width: int = 640
    sun_level: float = 0.5
    min_separation: float = 0.12
    occlusion_percentile: float = 92


@dataclass
class DashboardConfig:
    host: str = "127.0.0.1"
    port: int = 5000


@dataclass
class Config:
    camera: CameraConfig = field(default_factory=CameraConfig)
    location: LocationConfig = field(default_factory=LocationConfig)
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)
    dashboard: DashboardConfig = field(default_factory=DashboardConfig)

    @property
    def data_dir(self) -> Path:
        p = Path(self.capture.data_dir)
        if not p.is_absolute():
            p = REPO_ROOT / p
        return p

    @property
    def frames_dir(self) -> Path:
        return self.data_dir / "frames"

    @property
    def analysis_dir(self) -> Path:
        return self.data_dir / "analysis"


def _merge(dc, data: dict):
    for key, val in (data or {}).items():
        if hasattr(dc, key):
            setattr(dc, key, val)
    return dc


def load_config(path: str | os.PathLike | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    raw = {}
    if path.exists():
        raw = yaml.safe_load(path.read_text()) or {}
    cfg = Config()
    _merge(cfg.camera, raw.get("camera", {}))
    _merge(cfg.location, raw.get("location", {}))
    _merge(cfg.capture, raw.get("capture", {}))
    _merge(cfg.analysis, raw.get("analysis", {}))
    _merge(cfg.dashboard, raw.get("dashboard", {}))
    return cfg
