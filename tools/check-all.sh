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
  weave viz "$out/$name.json" -o "$out/$name.html" >/dev/null
  pages+=("$out/$name.html")
done
# Large: a fixed 66x49 board, 59 spiders, 509 wires.
python3 - "$F/bench20-clifford.json" "$out/big-board.json" <<'PY'
import json, sys
from lattice_weave import core
d = json.load(open(sys.argv[1]))
b = core.board_family(c=30, r=20, inputs=len(d["inputs"]), outputs=len(d["outputs"]), t_factories=4)
json.dump(b, open(sys.argv[2], "w"))
PY
weave place "$F/bench20-clifford.json" --board "$out/big-board.json" --order greedy -o "$out/big.json" >/dev/null
weave viz "$out/big.json" -o "$out/big.html" >/dev/null
pages+=("$out/big.html")
# Two schedules of one circuit side by side: the search's and greedy's on a fixed board.
python3 -c "
import json; from lattice_weave import core
json.dump(core.board_family(c=8, r=8, inputs=4, outputs=4, t_factories=2), open('$out/square-board.json', 'w'))"
weave place "$F/fusion-q4-s0.json" --board "$out/square-board.json" --order greedy -o "$out/cmp-b.json" >/dev/null
weave viz "$out/fusion-q4-s0.json" "$out/cmp-b.json" -o "$out/compare.html" >/dev/null
pages+=("$out/compare.html")
node "$root/tools/check.js" "${pages[@]}"
# The GUI: a few compiles through all eight steps, with live progress.
port=8799
weave serve --port "$port" >"$out/serve.log" 2>&1 &
serve_pid=$!
trap 'kill "$serve_pid" 2>/dev/null || true' EXIT
for _ in $(seq 50); do
  curl -sf "http://127.0.0.1:$port/" >/dev/null && break
  sleep 0.2
done
node "$root/tools/check-gui.js" "http://127.0.0.1:$port/"
