"""The price network: one of zeros changes nothing, any one packs right, and
a tiny run of the whole command."""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("lattice_weave._core")

from lattice_weave import core, models, price_net, route_costs, single  # noqa: E402
from lattice_weave.volume_check import check_volume  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DIAGRAMS = sorted((ROOT / "crates/lattice-weave/tests/fixtures/diagrams").glob("[cf]*.json"))[::4]
BASE = route_costs.load(ROOT / "models/route/route-big.json")


@pytest.mark.parametrize("path", DIAGRAMS, ids=lambda p: p.stem)
def test_an_untrained_network_changes_nothing_and_a_wild_one_packs_right(path):
    d = json.loads(path.read_text())
    s = single.load_scorer(models.default(models.BOARD))
    today = single.compile_safe(d, s, route_costs=BASE, instructions=False)["schedule"]
    assert single.compile_safe(d, s, route_costs=BASE + price_net.first(3).tolist(), instructions=False)["schedule"] == today
    changed = 0
    for seed in range(4):
        wild = (3 * np.random.default_rng(seed).normal(size=price_net.size())).tolist()
        sch = single.compile_safe(d, s, route_costs=BASE + wild, instructions=False)["schedule"]
        assert check_volume(sch) == []
        changed += sch != today
    assert changed


def test_the_whole_command_runs_carries_on_and_its_file_is_used(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(price_net.QUICK, "steps", 2)
    monkeypatch.setitem(price_net.QUICK, "pairs", 8)
    args = ["run", "-o", str(tmp_path), "--quick", "--workers", "2"]
    assert price_net.main(args) == 0
    assert "problems in 0 circuits. Circuits that failed: 0." in (tmp_path / "test.md").read_text()
    f = tmp_path / "price-net.json"
    costs = route_costs.load(f)
    assert costs[:7] == BASE and len(costs) == 7 + price_net.size()
    before = f.read_text()
    assert price_net.main(args) == 0 and f.read_text() == before
    with pytest.raises(SystemExit, match="other settings"):
        price_net.main([*args, "--seed", "5"])
    with pytest.raises(ValueError, match="route_costs"):
        core.pack(DIAGRAMS[0].read_text(), [], [], route_costs=costs[:-1])
