"""The `pyfock-gui` command: run the GUI on this computer and show it in a window of its own.

The GUI is a Streamlit app, so this starts a Streamlit server that only this computer can reach, waits until it
answers and opens it in a window (pywebview, which uses the system's own web view), or in the browser with --browser
or where no window can be opened. Closing the window, or Ctrl+C, stops the server. Calculations of the Home page are
processes of their own (see jobs.py) and continue.
"""
import argparse
import http.client
import os
import socket
import subprocess
import sys
import time
import webbrowser
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
HOST = "127.0.0.1"
DEFAULT_PORT = 8501
START_TIMEOUT_S = 120  # the very first start reads and compiles all of Streamlit, slow on a cold or network disk


def app_folder():
    for folder in (HERE / "app", HERE.parent):  # the installed package, or a checkout of the repository
        if (folder / "Home.py").is_file():
            return folder
    sys.exit("pyfock-gui: the app's files are missing. Install it again: pip install --force-reinstall --no-deps pyfock-gui")


def in_use(port):
    # Connecting finds a server on any address; binding would succeed next to one that listens on all of them.
    with socket.socket() as probe:
        probe.settimeout(1)
        return probe.connect_ex((HOST, port)) == 0


def choose_port(wanted=None):
    """The wanted port, or the default one (the window keeps the chosen theme per port), or else any free one."""
    if wanted and in_use(wanted):
        sys.exit(f"pyfock-gui: port {wanted} is in use. Leave out --port to use a free one.")
    if wanted or not in_use(DEFAULT_PORT):
        return wanted or DEFAULT_PORT
    with socket.socket() as probe:
        probe.bind((HOST, 0))
        return probe.getsockname()[1]


def start_server(app, port):
    options = {
        "server.address": HOST,
        "server.port": port,
        "server.headless": "true",          # do not open a browser, do not ask for an email address
        "server.fileWatcherType": "none",
        "browser.gatherUsageStats": "false",
        "client.toolbarMode": "viewer",     # no Deploy button
        "logger.level": "error",            # Streamlit's warnings are for developers
        "theme.base": "dark",               # as in .streamlit/config.toml
    }
    command = [sys.executable, str(HERE / "_server.py"), "run", str(app / "Home.py")]
    command += [f"--{name}={value}" for name, value in options.items()]
    env = dict(os.environ)
    env.setdefault("PYFOCK_GUI_MODE", "local")
    return subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, env=env)


def wait_until_ready(server, port):
    deadline = time.monotonic() + START_TIMEOUT_S
    while time.monotonic() < deadline:
        if server.poll() is not None:
            sys.exit(f"pyfock-gui: the server stopped while starting (exit code {server.returncode}).")
        connection = http.client.HTTPConnection(HOST, port, timeout=2)  # unlike urllib, it never uses a proxy
        try:
            connection.request("GET", "/_stcore/health")
            if connection.getresponse().status == 200:
                return
        except (OSError, http.client.HTTPException):
            pass
        finally:
            connection.close()
        time.sleep(0.1)
    sys.exit(f"pyfock-gui: the server did not start within {START_TIMEOUT_S} seconds.")


def show_window(app, url, server):
    """Show the GUI in a window until it is closed. False when no window can be opened here."""
    try:
        import webview
        webview.settings["ALLOW_DOWNLOADS"] = True
        window = webview.create_window("PyFock GUI", url, width=1440, height=920, min_size=(480, 480), text_select=True)

        def close_with_server():
            server.wait()
            if not window.events.closed.is_set():
                window.destroy()

        # Windows takes only .ico files. private_mode=False keeps the theme chosen in the settings.
        icon = None if sys.platform == "win32" else str(app / "logo_pyfock_icon.png")
        webview.start(close_with_server, icon=icon, private_mode=False)
        return True
    except Exception as exc:
        print(f"No window could be opened ({str(exc).strip() or type(exc).__name__}), so the GUI opens in your browser.")
        if sys.platform.startswith("linux"):
            print('For a window, install Qt for it: pip install "pyfock-gui[qt]"')
        return False


def show_browser(url, server):
    webbrowser.open(url)
    print("Press Ctrl+C here to stop the GUI.", flush=True)
    server.wait()


def stop_server(server):
    server.stdin.close()  # see _server.py
    try:
        server.wait(5)
    except subprocess.TimeoutExpired:
        server.kill()


def main():
    parser = argparse.ArgumentParser(prog="pyfock-gui", description="Run the PyFock GUI on this computer.")
    parser.add_argument("--browser", action="store_true", help="open the GUI in the browser instead of its own window")
    parser.add_argument("--port", type=int, help=f"port of the local server (default: {DEFAULT_PORT}, or a free one)")
    parser.add_argument("--version", action="version", version=metadata.version("pyfock-gui"))
    arguments = parser.parse_args()

    app, port = app_folder(), choose_port(arguments.port)
    url = f"http://{HOST}:{port}"
    print("Starting the PyFock GUI ...", flush=True)
    server = start_server(app, port)
    try:
        wait_until_ready(server, port)
        print(f"The PyFock GUI runs at {url}\nThe first start after installing can take a minute until the page appears.", flush=True)
        if arguments.browser or not show_window(app, url, server):
            show_browser(url, server)
    except KeyboardInterrupt:
        pass
    finally:
        stop_server(server)
