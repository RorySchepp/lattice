#!/usr/bin/env bash
# Viewer acceptance: placements of every example diagram (on the board the
# board search picks, on a random board, on a large board, two side by
# side) and schedules of a few open in the layer viewer and replay every layer in every view
# without errors; the 3D viewer opens a few. Needs node with playwright.
#
#   crates/lattice-weave/viz/check-all.sh [OUT_DIR]
set -euo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
out="${1:-$(mktemp -d)}"
mkdir -p "$out"
cd "$root"
cargo build --release --quiet --bin weave
L=./target/release/weave
F=crates/lattice-weave/tests/fixtures/diagrams
pages=()
i=0
for d in "$F"/*.json; do
  name=$(basename "$d" .json)
  case "$name" in bench*) continue ;; esac
  i=$((i + 1))
  $L place "$d" -o "$out/$name.vol.json" >/dev/null 2>&1
  $L viz --layers "$out/$name.vol.json" -o "$out/$name.html" >/dev/null 2>&1
  pages+=("$out/$name.html")
  if (( i % 3 == 0 )); then
    # A random board; some are too small for the diagram: try others.
    for b in "$i" $((i + 100)) $((i + 200)) $((i + 300)) $((i + 400)); do
      $L board random --seed "$b" --inputs "$(python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))['inputs']))" "$d")" \
        --outputs "$(python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))['outputs']))" "$d")" -o "$out/rb.json" >/dev/null 2>&1
      if $L place "$d" --board "$out/rb.json" -o "$out/$name-random.vol.json" >/dev/null 2>&1; then
        $L viz --layers "$out/$name-random.vol.json" -o "$out/$name-random.html" >/dev/null 2>&1
        pages+=("$out/$name-random.html")
        break
      fi
    done
  fi
done
# Large: a 60x59 board, 59 spiders, 509 wires.
$L board family --cols single --rows single -c 30 -r 30 --inputs 20 --outputs 20 --t-ports 4 --s-sources 4 -o "$out/big-board.json" >/dev/null 2>&1
$L place "$F/bench20-clifford.json" --board "$out/big-board.json" --order greedy -o "$out/big.vol.json" >/dev/null 2>&1
$L viz --layers "$out/big.vol.json" -o "$out/big.html" >/dev/null 2>&1
pages+=("$out/big.html")
# Two placements of one circuit side by side: the search's and greedy's on a square board.
$L board family --cols single --rows single -c 8 -r 8 --inputs 4 --outputs 4 --t-ports 2 --s-sources 2 -o "$out/square-board.json" >/dev/null 2>&1
$L place "$F/fusion-q4-s0.json" --board "$out/square-board.json" --order greedy -o "$out/cmp-b.vol.json" >/dev/null 2>&1
$L viz --layers "$out/fusion-q4-s0.vol.json" "$out/cmp-b.vol.json" -o "$out/compare.html" >/dev/null 2>&1
pages+=("$out/compare.html")
# Schedules (weave-schedule) of a few placements, alone and beside a placement.
for name in clifford-q3-s1 fusion-q5-s2 fusion-q4-s0; do
  python3 -m lattice_weave.schedule "$out/$name.vol.json" -o "$out/$name.schedule.json" >/dev/null
  $L viz --layers "$out/$name.schedule.json" -o "$out/$name-schedule.html" >/dev/null 2>&1
  pages+=("$out/$name-schedule.html")
done
$L viz --layers "$out/fusion-q4-s0.schedule.json" "$out/cmp-b.vol.json" -o "$out/compare-schedule.html" >/dev/null 2>&1
pages+=("$out/compare-schedule.html")
node "$root/crates/lattice-weave/viz/check.js" "${pages[@]}"
# The 3D viewer.
vols=()
for name in clifford-q3-s1 fusion-q5-s2 bench20-fusion; do
  $L place "$F/$name.json" --viz "$out/volume-$name.html" >/dev/null 2>&1
  vols+=("$out/volume-$name.html")
done
# A schedule holds the whole volume: the 3D viewer opens it too.
$L viz "$out/fusion-q5-s2.schedule.json" -o "$out/volume-schedule.html" >/dev/null 2>&1
vols+=("$out/volume-schedule.html")
node "$root/crates/lattice-weave/viz/check-volume.js" "${vols[@]}"
