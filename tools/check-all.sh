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
jobs=$(nproc 2>/dev/null || echo 2)
one() {
  local name; name=$(basename "$1" .json)
  weave place "$1" -o "$2/$name.json" >/dev/null
  weave viz "$2/$name.json" -o "$2/$name.html" >/dev/null
}
export -f one
fixtures=()
for d in "$F"/*.json; do
  name=$(basename "$d" .json)
  case "$name" in bench*) continue ;; esac
  fixtures+=("$d")
  pages+=("$out/$name.html")
done
printf '%s\0' "${fixtures[@]}" | xargs -0 -P "$jobs" -I{} bash -euo pipefail -c 'one "$1" "$2"' _ {} "$out"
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
# Pages in parallel, a few per browser; xargs fails if any check does.
printf '%s\0' "${pages[@]}" | xargs -0 -P "$jobs" -n 6 node "$root/tools/check.js"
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
