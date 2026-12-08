"""Re-export settings under app.core.config for callers using either path."""

from app.config import Settings, get_settings

__all__ = ["Settings", "get_settings"]
