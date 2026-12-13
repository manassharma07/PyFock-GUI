"""Run the tests as the hosted app unless a test asks for local mode (PYFOCK_GUI_MODE=local)."""
import os

os.environ.setdefault("PYFOCK_GUI_MODE", "hosted")
