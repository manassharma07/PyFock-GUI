"""The GUI's Streamlit server, started by launcher.py as a process of its own.

It runs as a script instead of `python -m streamlit`, which would put the folder the user is in on the import path:
a file called ase.py or random.py there would then replace the real module.
"""
import os
import sys
import threading


def _stop_with_launcher():
    # The launcher holds the other end of this pipe. It closes however the launcher ends, also when it is killed.
    sys.stdin.buffer.read()
    os._exit(0)


if __name__ == "__main__":
    threading.Thread(target=_stop_with_launcher, daemon=True).start()
    from streamlit.web.cli import main
    main(prog_name="streamlit")
