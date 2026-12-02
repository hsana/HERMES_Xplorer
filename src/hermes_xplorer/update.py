"""Check whether the installed HERMES Xplorer is up to date with its GitHub repository."""
from __future__ import annotations

import json
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

from . import __version__

REPO = "hsana/HERMES_Xplorer"
BRANCH = "main"
ROOT = Path(__file__).resolve().parents[2]          # the checkout, for an editable install
RAW_INIT = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/src/hermes_xplorer/__init__.py"
COMPARE = "https://api.github.com/repos/" + REPO + "/compare/{base}...{head}"
INSTALL_PIP = f"pip install --upgrade git+https://github.com/{REPO}.git"


def _fetch(url: str, timeout: float = 10.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "hermes-xplorer-update-check"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode()


def version_tuple(v: str) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", v)[:4])


def parse_version(text: str) -> str | None:
    m = re.search(r"__version__\s*=\s*['\"]([^'\"]+)['\"]", text)
    return m.group(1) if m else None


def local_commit(root: Path = ROOT) -> str | None:
    """HEAD of the checkout this package runs from (None when it is not a git checkout)."""
    if not (root / ".git").exists():
        return None
    try:
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                             text=True, timeout=10, check=True)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def check(fetch=_fetch, installed: str = __version__, commit: str | None = None) -> dict:
    """Compare the installed copy with the GitHub repository.

    Returns {status, installed, latest, message, how_to_update}; status is one of
    'up_to_date', 'update_available', 'ahead' (local changes not on GitHub) or 'unknown'.
    """
    commit = local_commit() if commit is None else commit
    res = {"status": "unknown", "installed": installed, "latest": None, "commit": commit,
           "how_to_update": f"git -C {ROOT} pull" if commit else INSTALL_PIP}
    try:
        latest = parse_version(fetch(RAW_INIT))
    except (urllib.error.URLError, OSError, ValueError) as e:
        code = getattr(e, "code", None)
        why = ("the repository is private or not found" if code == 404 else
               f"no connection ({getattr(e, 'reason', e)})")
        res["message"] = f"Could not check for updates: {why}."
        return res
    res["latest"] = latest
    if latest is None:
        res["message"] = "Could not read the version number on GitHub."
        return res
    if version_tuple(latest) > version_tuple(installed):
        res.update(status="update_available",
                   message=f"A newer version is available: {latest} (installed {installed}).")
        return res
    if version_tuple(latest) < version_tuple(installed):
        res.update(status="ahead", message=f"Installed version {installed} is newer than GitHub ({latest}).")
        return res
    if commit:                                      # same version number: compare commits
        try:
            cmp = json.loads(fetch(COMPARE.format(base=commit, head=BRANCH)))
            st, n = cmp.get("status"), cmp.get("ahead_by", 0)
            if st == "ahead":
                res.update(status="update_available",
                           message=f"Version {installed}, but GitHub has {n} newer commit(s).")
                return res
            if st in ("behind", "diverged"):
                res.update(status="ahead", message=f"Version {installed}: your copy has commits "
                                                   "that are not on GitHub.")
                return res
        except (urllib.error.URLError, OSError, ValueError) as e:
            if getattr(e, "code", None) == 404:
                res.update(status="ahead", message=f"Version {installed}: your current commit is not "
                                                   "on GitHub (unpushed changes).")
                return res
            res.update(status="up_to_date",
                       message=f"Version {installed} matches GitHub (commits not compared: offline or rate-limited).")
            return res
    res.update(status="up_to_date", message=f"HERMES Xplorer {installed} is up to date.")
    return res
