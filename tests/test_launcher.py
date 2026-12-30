"""The pip package: the `pyfock-gui` command's server, and what pyproject.toml puts into the package."""
import http.client
import os
import socket
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

from gui_common import REQUIRED_PYFOCK
from pyfock_gui import launcher

ROOT = Path(__file__).resolve().parents[1]


class PackageTest(unittest.TestCase):
    def setUp(self):
        self.project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    def test_asks_for_the_pyfock_the_gui_needs(self):
        self.assertIn(f"pyfock>={REQUIRED_PYFOCK}", self.project["project"]["dependencies"])

    def test_every_file_the_app_uses_is_included(self):
        patterns = self.project["tool"]["setuptools"]["package-data"]["pyfock_gui.app"]
        included = {path for pattern in patterns for path in ROOT.glob(pattern)}
        for folder in ("pages", "mol_viewer_frontend", "structures"):
            files = {path for path in (ROOT / folder).rglob("*") if path.is_file() and "__pycache__" not in path.parts and path.name != ".DS_Store"}
            self.assertTrue(files)
            self.assertEqual(files - included, set())
        self.assertEqual(set(ROOT.glob("*.png")) - included, set())

    def test_the_hosted_app_keeps_its_own_environment(self):
        self.assertTrue((ROOT / "environment.yml").is_file())
        self.assertFalse((ROOT / "uv.lock").exists())  # Streamlit Community Cloud would use it instead


class ServerTest(unittest.TestCase):
    def test_starts_on_this_computer_only_and_stops_with_the_launcher(self):
        port = launcher.choose_port()
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, PYFOCK_GUI_DATA_DIR=folder):
            server = launcher.start_server(launcher.app_folder(), port)
            try:
                launcher.wait_until_ready(server, port)
                connection = http.client.HTTPConnection(launcher.HOST, port, timeout=5)
                connection.request("GET", "/")
                self.assertEqual(connection.getresponse().status, 200)
                connection.close()
                self.assertTrue(launcher.in_use(port))
                self.assertNotEqual(launcher.choose_port(), port)
                with self.assertRaisesRegex(SystemExit, "in use"):
                    launcher.choose_port(port)
            finally:
                launcher.stop_server(server)
        self.assertEqual(server.returncode, 0)  # by itself, not killed

    def test_a_server_that_cannot_start_is_reported(self):
        with socket.socket() as other:
            other.bind((launcher.HOST, 0))
            other.listen()
            port = other.getsockname()[1]
            server = launcher.start_server(launcher.app_folder(), port)
            with self.assertRaisesRegex(SystemExit, "stopped while starting"):
                # Something answers on the port, but not with Streamlit's health page.
                launcher.wait_until_ready(server, port)
            launcher.stop_server(server)


if __name__ == "__main__":
    unittest.main()
