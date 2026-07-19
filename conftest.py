"""Ensures the project root is on sys.path so `from src import ...` works
regardless of the directory pytest is invoked from."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
