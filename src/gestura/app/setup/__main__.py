"""Start the setup application prototype (GES-93).

    python -m gestura.app.setup
    python -m gestura.app.setup --rooms <file>.json
    python -m gestura.app.setup --replay <command log>.ndjson

The saved rooms are kept on this computer, by default in the user's application data folder
(not in the repository).
"""
import argparse
import os
import sys


def default_rooms_path():
    from PySide6.QtCore import QStandardPaths
    folder = QStandardPaths.writableLocation(QStandardPaths.AppDataLocation)
    if not folder:  # Qt found no application data folder: use one in the home folder, not the working folder
        folder = os.path.join(os.path.expanduser("~"), ".gestura-setup")
    return os.path.join(folder, "rooms.json")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m gestura.app.setup",
                                description="Gestura setup application prototype (GES-93).")
    p.add_argument("--rooms", help="JSON file with the saved rooms (default: application data folder)")
    p.add_argument("--replay", metavar="COMMAND_LOG",
                   help="show the gestures of a recorded session: a command log written by "
                        "python -m gestura.runtime.replay (GES-102), instead of the simulate buttons")
    args = p.parse_args(argv)
    replay = None
    if args.replay:
        from gestura.app.setup.sources import ReplayError, load_replay
        try:
            replay = load_replay(args.replay)
        except ReplayError as e:
            sys.exit(f"error: {e}")
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        sys.exit("PySide6 is not installed: pip install -r requirements.txt")
    from gestura.app.setup.window import SetupWindow

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setOrganizationName("Gestura")
    app.setApplicationName("Gestura setup")
    window = SetupWindow(args.rooms or default_rooms_path(), replay=replay)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
