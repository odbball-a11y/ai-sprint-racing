"""Check for, and install, a newer version of the game from its GitHub page (user, 27 Nov 2026:
"add an update game into the repo version, then my son can just check for updates. Only
updates to game not his cars or their history").

Only a downloaded copy has `release.json` (written by scripts/make_release.py): {"repo":
"owner/name", "version": "..."}.  Without it (the developer's own folder) nothing here runs.

An update replaces the game's code (game, sim, ai, tracks: old files removed), adds or
updates the pictures and house rivals, and a few top-level files.  It never touches the
stables (racers, their training and history), settings, controls, records or training.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RELEASE = ROOT / "release.json"
MIRRORED = ["game", "sim", "ai", "tracks"]                 # replaced exactly
MERGED = ["assets", "house", "house_full"]                 # added to and updated, never emptied
FILES = ["league.py", "requirements.txt", "requirements-gpu.txt", "README.md", "Play.bat",
         "Play (NVIDIA GPU).bat", "Update.bat", ".gitattributes", ".gitignore", "config/options_needs.json",
         "release.json"]
NEVER = ("stable", "stable_full", "settings.json", "config/controls.json", "config/options.json")
TIMEOUT = 20

LATEST: dict | None = None        # what the background check found: {"version": ...} or None


def info() -> dict | None:
    """This copy's release.json, or None when it is not a downloaded copy."""
    try:
        return json.loads(RELEASE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def installed() -> bool:
    return info() is not None


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "ai-sprint-racing-updater"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return r.read()


def remote() -> dict:
    """The release.json on GitHub now."""
    here = info()
    return json.loads(_get(f"https://raw.githubusercontent.com/{here['repo']}/main/release.json"))


def newer(theirs: dict | None) -> bool:
    here = info()
    return bool(here and theirs and str(theirs.get("version", "")) > str(here.get("version", "")))


def check_in_background() -> None:
    """Look once for a newer version (the main menu shows a note); quietly nothing if offline."""
    def run():
        global LATEST
        try:
            LATEST = remote()
        except Exception:                                # noqa: BLE001 - offline: no note
            LATEST = None
    if installed():
        threading.Thread(target=run, daemon=True).start()


def install(folder: Path, root: Path = ROOT, say=print) -> bool:
    """Copy the game from an unzipped `folder` into `root`.  Returns whether the add-ons
    (requirements.txt) changed."""
    folder, root = Path(folder), Path(root)
    old_reqs = (root / "requirements.txt").read_text(encoding="utf-8") if (root / "requirements.txt").exists() else ""
    for name in MIRRORED:
        if (folder / name).is_dir():
            say(f"Updating {name}...")
            if (root / name).exists():
                shutil.rmtree(root / name)
            shutil.copytree(folder / name, root / name)
    for name in MERGED:
        if (folder / name).is_dir():
            shutil.copytree(folder / name, root / name, dirs_exist_ok=True)
    for name in FILES:
        if (folder / name).is_file():
            target = root / name
            if name == "Update.bat" and os.environ.get("AISR_FROM_BAT"):
                target = root / "Update.new.bat"        # Update.bat is running: it swaps itself in at its end
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(folder / name, target)
    new_reqs = (root / "requirements.txt").read_text(encoding="utf-8") if (root / "requirements.txt").exists() else ""
    return new_reqs != old_reqs


def update(say=print) -> str:
    """Download the newest version and install it.  Returns a message for the player."""
    here = info()
    with tempfile.TemporaryDirectory(prefix="ai-sprint-racing-") as tmp:
        say("Downloading the newest version...")
        archive = Path(tmp) / "game.zip"
        archive.write_bytes(_get(f"https://github.com/{here['repo']}/archive/refs/heads/main.zip"))
        say("Unpacking...")
        with zipfile.ZipFile(archive) as z:
            z.extractall(tmp)
        folder = next(p for p in Path(tmp).iterdir() if p.is_dir())
        for name in NEVER:                                # belt and braces: his things are never copied
            target = folder / name
            if target.is_dir():
                shutil.rmtree(target)
            elif target.exists():
                target.unlink()
        if install(folder, say=say):
            say("Installing add-ons...")
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(ROOT / "requirements.txt")],
                           cwd=ROOT, check=False)
    return f"Updated to version {info().get('version', '?')}."


def restart() -> None:
    """Start the game again (the new version) in a new process; the caller quits this one."""
    flags = 0x00000008 if os.name == "nt" else 0          # DETACHED_PROCESS: no extra console window
    subprocess.Popen([sys.executable, "-m", "game"] + sys.argv[1:], cwd=ROOT, creationflags=flags,
                     env=dict(os.environ))
