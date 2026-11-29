import json

import pytest

from hermes_xplorer import lines


def test_neighbours_known_blends():
    # Mg II 4481 sits ~ +650 km/s from He I 4471, and vice versa
    near_he = dict(lines.neighbours(4471.48, 1200.0))
    assert "Mg II 4481" in near_he and near_he["Mg II 4481"] == pytest.approx(647, abs=5)
    near_mg = dict(lines.neighbours(4481.13, 1200.0))
    assert near_mg["He I 4471"] == pytest.approx(-646, abs=5)
    # Halpha shows up in the C II 6578 panel, Hdelta in the N III 4097 panel
    assert dict(lines.neighbours(6578.05, 1000.0))["Hα 6563"] == pytest.approx(-695, abs=5)
    assert dict(lines.neighbours(4097.31, 1000.0))["Hδ 4102"] == pytest.approx(324, abs=5)


def test_neighbours_excludes_self_and_respects_window():
    for lam in (4471.48, 4861.33, 6562.80):
        assert all(abs(v) > 30 for _, v in lines.neighbours(lam, 3000.0))
    narrow = lines.neighbours(4471.48, 300.0)
    assert narrow == [] or all(abs(v) <= 300 for _, v in narrow)
    v = [x[1] for x in lines.neighbours(5000.0, 20000.0)]
    assert v == sorted(v)


def test_markers_have_no_duplicates():
    waves = [w for w, _ in lines.MARKERS]
    assert len(waves) == len(set(waves)) and waves == sorted(waves)


def test_default_widths_are_500_and_persist(tmp_path):
    w = lines.load_widths()
    assert set(w.values()) == {500.0} and len(w) == len(lines.LINES)
    assert all(l[3] == 500.0 for l in lines.LINES)
    w["Hα 6563"] = 1200.0
    lines.save_widths(w)
    assert lines.load_widths()["Hα 6563"] == 1200.0 and lines.load_widths()["Hβ 4861"] == 500.0
    saved = json.loads(lines.CONFIG_FILE.read_text())
    assert saved == {"half_width_kms": {"Hα 6563": 1200.0}}          # only the changes are stored
    lines.CONFIG_FILE.write_text("{ not json")
    assert set(lines.load_widths().values()) == {500.0}              # a damaged file is ignored
    lines.CONFIG_FILE.write_text(json.dumps({"half_width_kms": {"Hα 6563": -5, "Nope": 3}}))
    assert set(lines.load_widths().values()) == {500.0}              # out-of-range / unknown entries ignored
