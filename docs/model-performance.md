# Performance of the learned models

Measured on 2026-12-19 on a 10-core Apple silicon Mac. Two models:

* the **board picker** (`lattice_weave.board_model`) proposes the boards the
  board search starts from, and can choose the number of T factories;
* the **order model** (`lattice_weave.order_model`) proposes the order in
  which the packer places spiders.

Volume is `(width * height + 15 * T factories) * steps`: each factory counts as
15 tiles. Earlier versions of this report left the factories out, so their
volumes cannot be compared with these.

## Summary

* **Board picker: use it.** With 2 T factories it gives 7% smaller volumes than
  the built-in search on the nine `scale` circuits on average, and was larger
  on none.
* **Use more than 2 T factories.** Letting the model choose among 2, 4, 8 and 16
  gives volumes 43-44% smaller than the built-in search with 2. Most of that
  comes from having more factories: always using 8 does nearly as well.
* **Order model: a small gain, and only beside the built-in orders.** Adding
  nine of its orders to the six built-in ones lowers the volume by 0.5-1.3%.
  Adding as many random orders gives 0.2-0.9%.
* **Still unsolved:** some `clifford` circuits with few qubits and many gates
  (9-14 qubits, 900-1,200 gates) fit no board that either search tries.

Volumes were compared, not schedules: except in the one example below, the
volume checker was not run on these results, and the replay was run on none. A
model only chooses boards or orders; the packer applies its usual rules to
either.

## Board picker

### Models

| Checkpoint | Training and held-out records | What it adds |
|---|---|---|
| `board.pt` | 2,032 | 2-16 qubits, 10-200 gates (plus the fixtures), 2 T factories |
| `board-large.pt` | 2,782 | 16-32 qubits, up to 600 gates |
| `board-fail.pt` | 3,778 | 1, 4 and 8 T factories, up to 1,200 gates, and learning from failed boards |
| `board-cost.pt` | 4,307 | 2 and 16 T factories on more circuits, the same circuits at 2, 4, 8 and 16, and factories counted in the volume |

Only `board-cost.pt` is still in `models/`; the earlier three were removed on
2026-12-20 and their results are kept here. A record is one circuit with one
number of T factories. A fifth of the circuits
are held out of training each time, with all their records. The `scale`
circuits were never trained on. The checkpoints are in `models/` and the data in
`data/`.

### `scale` circuits

Volume of the full search, started from the model's three boards, against the
built-in search (2 T factories, period 10):

| Circuit | Built-in | `board-cost.pt` | Ratio |
|---|---:|---:|---:|
| q8 clifford | 12,200 | 9,750 | 0.799 |
| q8 fusion | 10,112 | 10,112 | 1.000 |
| q12 clifford | 26,650 | 24,624 | 0.924 |
| q12 fusion | 20,330 | 19,053 | 0.937 |
| q16 clifford | 41,322 | 39,480 | 0.955 |
| q16 fusion | 32,912 | 28,560 | 0.868 |
| q24 clifford | 107,800 | 107,800 | 1.000 |
| q24 fusion | 75,520 | 67,398 | 0.892 |
| q32 clifford | 138,710 | 136,080 | 0.981 |
| **Mean ratio** | | | **0.929** |
| Total time | 17.6 s | 14.9 s | |

The earlier checkpoints have mean ratios of 0.962 (`board.pt`), 0.928
(`board-large.pt`) and 0.931 (`board-fail.pt`). With the number of factories
fixed, the last three are equally good.

### Choosing the number of T factories

The model chose among 2, 4, 8 and 16. "Best built-in" is the smallest volume of
the built-in search run at all four counts. On the `scale` circuits:

| Circuit | Built-in, 2 | 4 | 8 | 16 | Model's count | Model's volume |
|---|---:|---:|---:|---:|---:|---:|
| q8 clifford | 12,400 | 8,840 | **7,880** | 9,180 | 8 | 7,955 |
| q8 fusion | 10,112 | **8,625** | 8,970 | 11,861 | 4 | 8,625 |
| q12 clifford | 26,650 | 18,080 | **15,500** | 15,910 | 8 | 15,500 |
| q12 fusion | 20,330 | 15,080 | **15,048** | 16,769 | 8 | 13,860 |
| q16 clifford | 41,322 | 28,690 | 22,960 | **21,504** | 16 | 21,504 |
| q16 fusion | 32,912 | 21,593 | **18,250** | 20,284 | 8 | 18,000 |
| q24 clifford | 107,800 | 70,484 | 52,480 | **50,688** | 16 | 48,213 |
| q24 fusion | 75,520 | 45,980 | 36,708 | **31,168** | 16 | 31,168 |
| q32 clifford | 138,710 | 88,109 | **73,400** | 74,354 | 16 | 76,384 |

(The built-in search ran single-threaded here, which gave q8 clifford a slightly
different board than in the table above.)

The same, with 13 held-out random circuits. Volume ratios are geometric means:

| | 13 random | 9 `scale` |
|---|---:|---:|
| Model picked the best count | 11 | 8 |
| `board-fail.pt` picked the best count (it always chose 16) | 1 | 3 |
| Model's volume / best built-in | 0.992 | 0.989 |
| `board-fail.pt`'s volume / best built-in | 1.073 | 1.094 |
| Model's volume / built-in with 2 factories | 0.557 | 0.569 |
| Built-in always with 8 / best built-in | 1.001 | 1.034 |
| Model choosing / model always with 8 | 1.007 | 0.981 |

`board-fail.pt` learned from volumes without the factories, so more factories
always looked better to it. Choosing beats a fixed 8 only on `scale`, by 2%.

### Boards that fail

A proposal fails when the greedy order gets stuck on it or passes the step
limit. Learning from failed boards came with `board-fail.pt`. Three proposals per
circuit, on circuits neither of these two models was trained on:

| Circuits | Failed proposals: `board-large.pt` | `board-fail.pt` | All three failed: `board-large.pt` | `board-fail.pt` |
|---|---:|---:|---:|---:|
| 22 dense (500-1,200 gates), 4 T factories | 45 of 66 | 5 of 66 | 14 | 0 |
| 40 with 10-300 gates, 4 T factories | 18 of 120 | 6 of 120 | 1 | 0 |
| 40 with 10-300 gates, 8 T factories | 31 of 120 | 4 of 120 | 4 | 0 |

`board-cost.pt`, on its own held-out circuits (not the same ones, so the two
tables cannot be compared directly):

| Circuits | Failed proposals | All three failed |
|---|---:|---:|
| 18 dense, 4 T factories | 3 of 54 | 0 |
| 40 with 10-300 gates, 4 T factories | 1 of 120 | 0 |
| 40 with 10-300 gates, 8 T factories | 0 of 120 | 0 |

The first proposal alone failed on 2 of the 18 dense circuits, so propose
three. On all 871 held-out records the first proposal failed on 1.4% and all
three on none. The model recognised 60% of the recorded boards that fail, and
wrongly rejected 1.4% of those that pack.

### Example

A random 20-qubit, 1,000-gate `clifford` circuit (seed 1). The volume checker
found no problems in any of the four schedules:

| Search | T factories | Steps | Volume |
|---|---:|---:|---:|
| Built-in | 2 | 716 | 207,640 |
| Built-in | 4 | 379 | 131,892 |
| `board-cost.pt` | 4 | 366 | 113,460 |
| `board-cost.pt`, choosing | 16 | 142 | 77,248 |

`weave place` and the GUI now choose the count by default (`auto`). Without a
model, they run the built-in search at several counts and keep the smallest
volume. The "built-in" columns above use the fixed counts they name.

## Order model

The ratios below compare orders on the same board with the same factories, so
counting the factories' tiles does not change them.

### Training

2,780 circuits of 2-32 qubits and 10-1,200 gates; two fitted no board. Of the
rest, 2,222 were for training and 556 held out. Training was 30 epochs of
imitation, then 400 steps of REINFORCE. On 100 held-out circuits, the
single most likely order compared with the best known volume:

| After | Mean volume against best known | Fits |
|---|---:|---:|
| Imitation | 1.057 | 95 |
| REINFORCE, 50 steps | 1.026 | 99 |
| REINFORCE, 200 steps | 1.035 | 98 |
| REINFORCE, 400 steps | 1.031 | 97 |

Nearly all the gain from REINFORCE came in the first 50 steps.

### Against the built-in orders

Held-out circuits, each on the board the built-in search chose. Ratios are
mean volumes against the best of the six built-in orders (below 1 is smaller).
"Model" is its most likely order plus eight draws (seven for dense circuits);
"random" is the same number of shuffled greedy orders.

| Circuits | Model, 1 order | Model alone | Random alone | Built-in + model | Built-in + random |
|---|---:|---:|---:|---:|---:|
| 200 small (2-16 qubits, 10-200 gates) | 1.019 | 1.003 | 1.002 | 0.994 | 0.998 |
| 83 medium (8-32 qubits, 50-300 gates) | 1.069 | 1.000 | 1.001 | 0.995 | 0.997 |
| 53 long (8-32 qubits, 300-600 gates) | 1.056 | 0.993 | 0.998 | 0.991 | 0.992 |
| 19 dense (12-32 qubits, 600-1,200 gates) | 1.049 | 0.993 | 0.997 | 0.987 | 0.991 |

* One order is not enough: it is 2-7% larger, and on 11 of the 355 circuits it
  did not fit (those are left out of that column's means).
* The model beats random orders by only 0.1-0.4 points in the last two columns,
  on small samples. Treat that gap as a hint.
* The boards were chosen by packing them with the built-in orders, which
  slightly favours those orders here.

## Learned step-by-step order

Measured on 2026-12-20 in a 4-core container. `models/step/step.json` holds the
13 weights of the step-by-step order (`order="learned"`), tuned by CMA-ES
for 150 generations of 11 candidates on 64 circuits each (2,208 training
circuits from `data/orders*.jsonl`, about 50 minutes), each candidate packing
alone against the greedy order.

| Held-out test | Result |
|---|---|
| Alone, 200 held-out circuits | 1.034 times the greedy order's volume |
| Beside the six built-in orders, 80 held-out medium and long circuits and 7 `scale` circuits | 0.997 times the portfolio's volume; smaller on 5 of 87 |

A weighted sum of these features does not beat the greedy order, which is
itself nearly such a sum. It is not used by default.

## Step network

`models/order/step-net.pt` gives every spider its own step-feature weights and a
bias from a graph network over the whole diagram. Trained on the same 2,208
circuits as `step.json` (its 570 held-out names kept out): round 0 imitated
each circuit's best pack among the six built-in orders and the linear step
order, then three rounds added the network's own best guess and six orders
drawn from it, kept any pack that beat the circuit's best and trained on its
choices. About 1 h 40 min on 4 cores (shared with the board training).

| Training round | Best known pack against greedy | Network's 7 orders against greedy | Circuits improved |
|---|---:|---:|---:|
| 0 (built-in orders) | 0.979 | | 2,208 |
| 1 | 0.975 | 0.982 | 331 |
| 2 | 0.973 | 0.981 | 223 |
| 3 | 0.971 | 0.981 | 139 |

Held out: 120 medium, long and dense circuits and 9 `scale` circuits, each on
its recorded board, every order packed alone (`weave-step-eval`). Volume
against the greedy order, geometric mean:

| Orders | Against greedy | Smaller | Larger | Did not fit |
|---|---:|---:|---:|---:|
| Best of the six built-in orders | 0.983 | 53 | 0 | 0 |
| Linear step order (`step.json`) | 1.080 | 19 | 57 | 8 |
| Order model, best guess | 1.039 | 30 | 47 | 2 |
| Order model, best of 9 | 0.980 | 63 | 12 | 0 |
| Step network, best guess | 1.014 | 28 | 52 | 6 |
| Step network, best of 9 | 0.981 | 60 | 17 | 0 |
| Six built-in + order model | 0.973 | 68 | 0 | 0 |
| Six built-in + step network | 0.975 | 68 | 0 | 0 |
| Six + order model + step network | 0.970 | 73 | 0 | 0 |

* The network's best guess is 2.3% smaller than the order model's and 6% smaller
  than the linear step order, but still 1.4% larger than greedy.
* Its best of 9 ties the order model's (0.1% apart). Next to both of them and
  the six built-in orders it lowers the volume by another 0.3%.
* Each round improved fewer circuits; more rounds would likely add a little.
* 177 of its schedules on held-out circuits passed the volume checker.

## Graph board picker

`models/board/board-graph.pt` reads the whole diagram (the order model's spider
features and message passing), then for each candidate board pools the
spiders with attention steered by the board, and predicts the log volume
and the chance of failing. Trained 40 epochs on the 15 `data/boards*.jsonl`
files with `board-cost.pt`'s 871 held-out records kept out, with a ranking
loss over each diagram's boards (about 35 min).

Ranking each held-out record's recorded boards (as `weave-board-train`
reports):

| | `board-cost.pt` | `board-graph.pt` | `board-cost.pt`, 47 dense | `board-graph.pt`, 47 dense |
|---|---:|---:|---:|---:|
| First choice is the best board | 52.5% | 56.1% | 44.7% | 40.4% |
| Best board in its top 3 | 78.7% | 82.4% | 72.3% | 68.1% |
| Extra volume of its first choice | 3.7% | 4.1% | 3.5% | 3.5% |
| First choice fails | 1.4% | 1.6% | 2.1% | 4.3% |
| Failed boards it predicts to fail | 59.9% | 59.9% | 82.4% | 82.4% |
| Packed boards it predicts to fail | 1.4% | 1.3% | 6.4% | 5.6% |

Packing the 47 held-out dense circuits and 40 others with each picker's
three best boards and every built-in order (`pack_top`, k = 3):

| Circuits | `board-graph.pt` volume against `board-cost.pt` | Smaller | Larger | Failed proposals, cost / graph | All three failed |
|---|---:|---:|---:|---:|---:|
| 47 dense | 0.986 | 10 | 7 | 7 / 6 of 141 | 1 / 1 |
| 40 others | 0.996 | 7 | 1 | 0 / 1 of 120 | 0 / 0 |

Every schedule passed the volume checker. Two other runs (no ranking loss;
more weight on failures and a wider network) ranked boards worse.

## Limits

* Factory period 10 only. The best number of factories depends on the period and
  on the 15 tiles assumed for each factory.
* The factory choice was tested on 22 circuits.
* Test circuits are random Clifford+T circuits, not real programs. Nothing
  larger than 32 qubits or 1,200 gates was tested.
* Each model was trained once, with one seed.

## Next steps

1. Run the model's orders beside the built-in ones and keep the smallest.
2. Let the searches try roomier boards when every board fails.
3. Test on real circuits, and beyond the sizes trained on.

## Reproducing

```bash
weave-board-eval models/board/board-cost.pt --set scale
weave-board-eval models/board/board-cost.pt --set scale --t-choices 2,4,8,16 --oracle
weave-order-eval models/order/order.pt --data data/orders-medium.jsonl --t-factories 4 --samples 8
```

The first command gives the first `scale` table, the second compares the factory
choices and the third compares the order model with the built-in orders. The
failed-board counts, the held-out factory choices and the comparison with
random orders came from one-off scripts that are not in the repository.
