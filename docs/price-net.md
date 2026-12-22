# The price network

The router looks for the cheapest path, so what a cell costs decides where
paths go. Seven fixed weights set that price from what is already built. The
price network scales it, cell by cell, and also sees what is still to come:

- the wires open spiders still owe, and how near the cell is to them;
- how much it lies between two columns that still need a wire;
- the free slots around it, and the columns beside it;
- the T states still to take, near a T port;
- how many spiders are still waiting, and how full the board is.

The search stays exact and new layers stay the last resort, so a bad price can
cost volume or time but never a failed or wrong pack. An untrained network
gives exactly today's prices.

## Run it

Once, to see that everything works (about a minute):

```bash
weave-price-net run -o runs/try-price --quick
```

The real run:

```bash
weave-price-net run -o runs/price-net
```

It needs no PyTorch and no GPU, and uses every core (`--workers N` for fewer).
Stop it whenever you like and give the same command to carry on; `--steps`
sets how long it trains (default 300). `runs/price-net/test.md` holds the
result, ending in **PASS** or **NOT YET**. To use the network:

```bash
cp runs/price-net/price-net.json models/route/
```

The GUI, `weave place` and `weave bench` then take it by themselves.

## How it learns

A pack cannot be differentiated, so the network learns by trying (evolution
strategies). Each step packs 256 circuits twice, with the network's 289 weights
nudged one way and the opposite way, and moves towards the nudges that gave
the smaller volume. The order and board stay fixed, so only the paths differ.
Every ten steps it packs validation circuits, and the best network there is
kept. The test uses circuits it never saw.

A board network learns from packs, so train or refresh it after installing a
price network, not before.
