#!/usr/bin/env bash
# M3 acceptance: viewer pages for many rollouts (random, handed over to the fallback,
# external fixes, a 60x59 board, a comparison, M6 heuristic and board search,
# a tampered schedule) replay
# in every view without errors, and broken schedules (M5) open at their
# fault. Needs node with playwright, and the Python package for M5.
#
#   crates/lattice-core/viz/check-all.sh [OUT_DIR]
set -euo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
out="${1:-$(mktemp -d)}"
mkdir -p "$out"
cd "$root"
cargo build --release --quiet --bin lattice
L=./target/release/lattice
F=crates/lattice-core/tests/fixtures/diagrams
pages=()
i=0
for d in "$F"/*.json; do
  name=$(basename "$d" .json)
  case "$name" in bench*) continue ;; esac
  i=$((i + 1))
  # A roomy board, and every third diagram a random board handed over to
  # the fallback after 20 random steps.
  $L rollout "$d" --column-layout --seed "$i" -o "$out/$name.json" --viz "$out/$name.html" >/dev/null 2>&1 || true
  pages+=("$out/$name.html")
  if (( i % 3 == 0 )); then
    # A random board; some are too small for the diagram (no page): try others.
    for b in "$i" $((i + 100)) $((i + 200)) $((i + 300)) $((i + 400)); do
      $L rollout "$d" --random-board "$b" --seed "$i" --external-fixes --max-steps 20 --viz "$out/$name-random.html" >/dev/null 2>&1 || true
      [[ -f "$out/$name-random.html" ]] && break
    done
    pages+=("$out/$name-random.html")
  fi
done
# Large: 60x59 board, 59 spiders, 509 wires.
$L board family --cols single --rows single -c 30 -r 30 --inputs 20 --outputs 20 --t-ports 4 --s-sources 4 -o "$out/big-board.json" >/dev/null 2>&1
$L rollout "$F/bench20-clifford.json" --board "$out/big-board.json" -o "$out/big.json" --viz "$out/big.html" >/dev/null 2>&1
pages+=("$out/big.html")
# Square: a 16x15 board.
$L board family --cols single --rows single -c 8 -r 8 --inputs 5 --outputs 5 --t-ports 2 --s-sources 2 -o "$out/square-board.json" >/dev/null 2>&1
$L rollout "$F/fusion-q5-s0.json" --board "$out/square-board.json" --seed 3 --viz "$out/square.html" >/dev/null 2>&1
pages+=("$out/square.html")
# Long: a narrow board, hundreds of steps.
$L rollout "$F/bench20-clifford.json" --column-layout -o "$out/long.json" --viz "$out/long.html" >/dev/null 2>&1
pages+=("$out/long.html")
# Comparison of two runs of one circuit and board.
$L rollout "$F/fusion-q4-s0.json" --seed 2 -o "$out/cmp-a.json" >/dev/null 2>&1
$L rollout "$F/fusion-q4-s0.json" --seed 3 --external-fixes -o "$out/cmp-b.json" >/dev/null 2>&1
$L viz "$out/cmp-a.json" "$out/cmp-b.json" -o "$out/compare.html" >/dev/null 2>&1
pages+=("$out/compare.html")
# M6: board search, the chosen schedule beside the fallback's on its board;
# and the heuristic on a narrow board.
$L search "$F/fusion-q5-s2.json" --viz "$out/search.html" >/dev/null 2>&1
pages+=("$out/search.html")
$L rollout "$F/bench20-fusion.json" --policy heuristic --viz "$out/heuristic.html" >/dev/null 2>&1
pages+=("$out/heuristic.html")
# A tampered schedule: two merges of one step share a lane tile (R2).
python3 - "$out/cmp-a.json" "$out/tampered.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
ms = s["merges"]
for i in range(1, len(ms)):
    if ms[i]["step"] == ms[i - 1]["step"]:
        ms[i]["region"].append(ms[i - 1]["region"][0])
        break
json.dump(s, open(sys.argv[2], "w"))
PY
$L viz "$out/tampered.json" -o "$out/tampered.html" >/dev/null 2>&1
pages+=("$out/tampered.html")
# M5: one page per kind of broken schedule, with the Python checker's
# findings; each must open at its fault. Needs the Python package (PyZX).
PY="${PYTHON:-python3}"
if "$PY" -c "import lattice.checker" 2>/dev/null; then
  $L rollout "$F/fusion-q4-s1.json" --column-layout --seed 25 -o "$out/mutation-source.json" >/dev/null 2>&1
  "$PY" -m lattice.mutate "$out/mutation-source.json" "$out/mutations" >/dev/null
  pages+=("$out"/mutations/*.html)
else
  echo "skipping mutation pages: the lattice Python package is not importable" >&2
fi
node "$root/crates/lattice-core/viz/check.js" "${pages[@]}"
# Spider placement: volume viewer pages.
vols=()
for name in clifford-q3-s1 fusion-q5-s2 bench20-fusion; do
  $L place "$F/$name.json" --viz "$out/volume-$name.html" >/dev/null 2>&1
  vols+=("$out/volume-$name.html")
done
node "$root/crates/lattice-core/viz/check-volume.js" "${vols[@]}"
