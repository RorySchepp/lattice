#!/usr/bin/env bash
# Viewer acceptance: schedules of every example diagram (on the board
# the network chooses, on a large fixed board, two side by side) open in the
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
# On fixed boards: a large one (66x49, 59 spiders, 509 wires), and one to show
# side by side with the network's for the same circuit.
python3 - "$F" "$out" <<'PY'
import json, sys
from lattice_weave import core
from lattice_weave.board_model import inputs
for name, out, c, r, t in (("bench20-clifford", "big", 30, 20, 4), ("fusion-q4-s0", "cmp-b", 8, 8, 2)):
    d = json.load(open(f"{sys.argv[1]}/{name}.json"))
    b = inputs.place(d, core.board_family(c=c, r=r, inputs=len(d["inputs"]), t_factories=t))
    json.dump(core.pack(d, b, core.greedy_order(d)), open(f"{sys.argv[2]}/{out}.json", "w"))
PY
weave viz "$out/big.json" -o "$out/big.html" >/dev/null
weave viz "$out/fusion-q4-s0.json" "$out/cmp-b.json" -o "$out/compare.html" >/dev/null
pages+=("$out/big.html" "$out/compare.html")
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
