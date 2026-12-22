# The ZX network

A circuit has many equal ZX diagrams, and some pack much smaller. The `auto`
level (the default) makes one:

1. Phases on the same parity are merged, which removes T states.
2. A setting is picked: how many wires removing one Clifford spider may add
   (none removed, only where it saves wires, 0, 2, 5, 10, or all removed).
3. The diagram is simplified with that setting alone.

The network picks the setting. It reads the diagram once, before any
simplification: each spider's phase and wires and what removing it would add.
Without a trained network, or when it is not sure enough, the setting is "where
that adds no wires". On 120 circuits of up to 300 gates that fixed setting
packed 15.9% smaller than plain fusion, and the best setting every time would
have saved about 2.6% more: that is the most the network can win.

## Train it

Training needs PyTorch (`pip install -e '.[ml]'`). Once, to see that everything
works (well under a minute):

```bash
weave-zx-net run -o runs/try-zx --quick
```

The real run:

```bash
weave-zx-net run -o runs/zx-net
```

It packs 5,000 circuits with every setting, using every core, then trains on
the GPU if there is one. Only training tries every setting. Stop it whenever you
like and give the same command to carry on. `runs/zx-net/test.md` holds the
result and ends in **PASS** or **NOT YET**. To use the network:

```bash
mkdir -p models/zx && cp runs/zx-net/zx-net.npz models/zx/
```

It is then used by itself. The volumes it learns from come from the board
picker, so train it after the board network is installed.

## Why PyZX and not QuiZX

QuiZX (0.4) simplifies much faster, but it cannot find a flow, which every
diagram here needs, and its Python package only simplifies whole diagrams, so
it cannot stop where wires would grow. The rewriting that was slow in PyZX is
now our own (`zx_rewrite.py`); PyZX still reads circuits and finds flows.
