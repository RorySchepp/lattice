# The board network

Chooses the one board a compile packs:

1. **ZX**: the circuit becomes a simplified ZX diagram.
2. **Flow**: which spider must come before which.
3. **Order**: greedy, fixed before any board.
4. **Board**: the order needs a number of slots, and only boards with that
   many are listed, so whatever is chosen fits. The network scores them.
5. **Pack**, once.

The network only chooses among safe boards, so a bad choice costs volume; it
never makes a pack fail or come out wrong. Many packs teach it; the compile
still packs once.

## Run it

Needs Python 3.11+ and [Rust](https://rustup.rs) 1.85+. From the repository:

```bash
python -m venv .venv && . .venv/bin/activate && pip install -e '.[ml]'
```

See that everything works (a few minutes at most):

```bash
weave-board-net run -o runs/try --quick
```

The real run:

```bash
weave-board-net run -o runs/board-net
```

It prints how far each part is and the time left. Stop it whenever you like
and give the same command to carry on. It uses every core for packing
(`--workers N` for fewer) and a CUDA GPU for training if there is one
(`--device cpu` or `mps` to choose).

It learns to keep W x H x steps small. T states are free, as TopoLS and SpiderLS
count: every lane tile on the board's edge is a T port, so the network learns
the layout alone.

To use the network, copy it over the repository's, which was trained on 3,000
circuits with the settings above:

```bash
cp runs/board-net/board-net.npz models/board/free-t.npz
```

After a change to the packer the old packs are out of date: start in a new
folder.

`runs/board-net/test.md` holds the result, ending in **PASS** or **NOT YET**.

## What the run does

1. **Packs** 3,000 circuits, each in the greedy order on 24 safe boards:
   some that today's picker likes, some it likes less, some at random. A fifth of the circuits are structured
   (adders, Toffoli ladders, hidden shift, QAOA-like, GHZ, one hub wired to
   many qubits), the rest random
   Clifford+T. Half are simplified to partial Clifford (the default), the rest
   to fusion or Clifford.
2. **Trains** a first network on those packs.
3. **Packs the 8 boards the network likes best** for every circuit, adds them
   to the data and trains again; twice. This shows it the boards it wrongly
   likes.
4. **Trains the final network**: three from different random starts, whose
   predictions are averaged.
5. **Tests** on 300 circuits never trained on, one pack each way, against
   today's picker.

| Option | Default | |
|---|---:|---|
| `--circuits` | 3000 | more is the surest way to a better network |
| `--rounds` | 2 | rounds of step 3 |
| `--boards` | 24 | boards packed per circuit at first |
| `--seeds` | 3 | networks averaged |
| `--qubits`, `--gates` | 2-32, 10-1200 | sizes of the circuits |
| `--epochs`, `--hidden`, `--layers` | 30, 96, 4 | training length and network size |

A folder holds one run's settings; use another folder to change them.

## The network

* **It reads the order.** Besides each spider's own numbers, it sees when the
  spider is placed, how long it stays open and how many are open with it;
  and for the whole order, curves of the open spiders, the T states used and
  the wires.
* **Spiders share what they know** with their neighbours for four rounds:
  along wires, along the flow both ways, and with the spiders placed just
  before and after.
* **Each board looks at the spiders** (attention) and gets one number: the
  steps it takes per spider. The tiles are known exactly, so they are added,
  not learned.
* **It is trained to choose.** The main loss is the extra volume of the board
  it would pick over the best packed; the exact volumes count for little.

The compile runs it with numpy alone; PyTorch is for training.

## When it passes

With one pack each on the test circuits, its boards' volume is below today's
picker's (`models/board/free-t.npz`; `--picker` for another) with the whole
95% interval below zero, no circuit size (or the structured ones) is worse on
average, and the volume checker finds nothing.

To test a network again, or on other sizes:

```bash
weave-board-net test runs/board-net/board-net.npz --gates 600-2000 -o runs/large
```
