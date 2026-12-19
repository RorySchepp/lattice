#!/usr/bin/env bash
# Viewer acceptance: schedules of every example diagram (on the board the
# board search picks, on a large fixed board, two side by side) open in the
# layer viewer and replay every step in every view without errors; the 3D
# viewer opens a few. Needs the package installed (pip install -e .) and
# node with playwright.
#
#   tools/check-all.sh [OUT_DIR]
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
out="${1:-$(mktemp -d)}"
mkdir -p "$out"
cd "$root"
F=crates/lattice-weave/tests/fixtures/diagrams
pages=()
for d in "$F"/*.json; do
  name=$(basename "$d" .json)
  case "$name" in bench*) continue ;; esac
  weave place "$d" -o "$out/$name.json" >/dev/null
  weave viz --layers "$out/$name.json" -o "$out/$name.html" >/dev/null
  pages+=("$out/$name.html")
done
# Large: a fixed 66x49 board, 59 spiders, 509 wires.
python3 - "$F/bench20-clifford.json" "$out/big-board.json" <<'PY'
import json, sys
from lattice_weave import core
d = json.load(open(sys.argv[1]))
b = core.board_family(c=30, r=20, inputs=len(d["inputs"]), outputs=len(d["outputs"]), t_factories=4, s_sources=4)
json.dump(b, open(sys.argv[2], "w"))
PY
weave place "$F/bench20-clifford.json" --board "$out/big-board.json" --order greedy -o "$out/big.json" >/dev/null
weave viz --layers "$out/big.json" -o "$out/big.html" >/dev/null
pages+=("$out/big.html")
# Two schedules of one circuit side by side: the search's and greedy's on a fixed board.
python3 -c "
import json; from lattice_weave import core
json.dump(core.board_family(c=8, r=8, inputs=4, outputs=4, t_factories=2, s_sources=2), open('$out/square-board.json', 'w'))"
weave place "$F/fusion-q4-s0.json" --board "$out/square-board.json" --order greedy -o "$out/cmp-b.json" >/dev/null
weave viz --layers "$out/fusion-q4-s0.json" "$out/cmp-b.json" -o "$out/compare.html" >/dev/null
pages+=("$out/compare.html")
# The 3D viewer.
for name in clifford-q3-s1 fusion-q5-s2 big; do
  weave viz "$out/$name.json" -o "$out/volume-$name.html" >/dev/null
  pages+=("$out/volume-$name.html")
done
node "$root/tools/check.js" "${pages[@]}"
