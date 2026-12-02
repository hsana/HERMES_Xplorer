import json
import urllib.error

from hermes_xplorer import update


def fake(version="0.2.0", compare=None, down=False, code=None):
    def fetch(url, timeout=10.0):
        if down:
            raise urllib.error.HTTPError(url, code, "x", {}, None) if code else urllib.error.URLError("offline")
        if "raw.githubusercontent" in url:
            return f'"""doc"""\n__version__ = "{version}"\n'
        if compare is None:
            raise urllib.error.URLError("offline")
        if isinstance(compare, int):
            raise urllib.error.HTTPError(url, compare, "x", {}, None)
        return json.dumps(compare)
    return fetch


def test_versions():
    assert update.parse_version('__version__ = "1.2.3"') == "1.2.3"
    assert update.version_tuple("0.10.0") > update.version_tuple("0.9.9")


def test_check_by_version():
    assert update.check(fake("0.2.0"), "0.2.0", commit="")["status"] == "up_to_date"
    r = update.check(fake("0.3.0"), "0.2.0", commit="")
    assert r["status"] == "update_available" and "0.3.0" in r["message"]
    assert update.check(fake("0.1.0"), "0.2.0", commit="")["status"] == "ahead"


def test_check_by_commit_when_version_equal():
    ahead = update.check(fake(compare={"status": "ahead", "ahead_by": 3}), "0.2.0", commit="abc")
    assert ahead["status"] == "update_available" and "3 newer" in ahead["message"]
    same = update.check(fake(compare={"status": "identical", "ahead_by": 0}), "0.2.0", commit="abc")
    assert same["status"] == "up_to_date"
    assert update.check(fake(compare={"status": "behind"}), "0.2.0", commit="abc")["status"] == "ahead"
    assert update.check(fake(compare=404), "0.2.0", commit="abc")["status"] == "ahead"      # unpushed commit
    assert update.check(fake(compare=None), "0.2.0", commit="abc")["status"] == "up_to_date"  # offline compare


def test_check_offline_or_private():
    off = update.check(fake(down=True), "0.2.0", commit="")
    assert off["status"] == "unknown" and "no connection" in off["message"]
    priv = update.check(fake(down=True, code=404), "0.2.0", commit="")
    assert priv["status"] == "unknown" and "private" in priv["message"]
