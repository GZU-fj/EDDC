#!/usr/bin/env python3
"""Compatibility wrapper for the offline-main CLI."""
from .main import main


if __name__ == "__main__":
    raise SystemExit(main())

