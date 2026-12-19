# Performance of the learned models

Measured on 2026-12-19 on a 10-core Apple silicon Mac. Two models:

* the **board picker** (`lattice_weave.board_model`) proposes the boards the
  board search starts from;
* the **order model** (`lattice_weave.order_model`) proposes the order in
  which the packer places spiders.

## Summary

* **Board picker: use it.** On the nine `scale` circuits it gives 10% smaller
  volumes than the built-in search on average, in about half the time. Learning
  from failed boards cut failed proposals on dense circuits from 45 to 5 of 66.
* **Order model: a small gain, and only beside the built-in orders.** Adding
  nine of its orders to the six built-in ones lowers the volume by 0.5-1.3%.
  Adding as many random orders gives 0.2-0.9%.
* **Still unsolved:** some `clifford` circuits with few qubits and many gates
  (9-14 qubits, 900-1,200 gates) fit no board that either search tries.

Volumes were compared, not schedules: the volume checker and the replay were
not run on these results. A model only chooses boards or orders; the packer
applies its usual rules to either.

## Board picker

### Models

| Checkpoint | Training and held-out circuits | What it adds |
|---|---|---|
| `board.pt` | 2,032 | 2-16 qubits, 10-200 gates (plus the fixtures), 2 T factories |
| `board-large.pt` | 2,782 | 16-32 qubits, up to 600 gates |
| `board-fail.pt` | 3,778 | 1, 4 and 8 T factories, up to 1,200 gates, and learning from failed boards |

A fifth of the circuits are held out of training each time. The `scale`
circuits were never trained on. Checkpoints and data are not in the repository
(`models/` and `data/` are ignored by git).

### `scale` circuits

Volume of the full search, started from the model's three boards, against the
built-in search (2 T factories, period 10):

| Circuit | Built-in | `board-fail.pt` | Ratio |
|---|---:|---:|---:|
| q8 clifford | 8,680 | 6,000 | 0.691 |
| q8 fusion | 6,272 | 5,811 | 0.926 |
| q12 clifford | 19,656 | 18,144 | 0.923 |
| q12 fusion | 13,910 | 12,483 | 0.897 |
| q16 clifford | 32,592 | 31,020 | 0.952 |
| q16 fusion | 24,752 | 20,400 | 0.824 |
| q24 clifford | 93,100 | 96,200 | 1.033 |
| q24 fusion | 61,360 | 53,058 | 0.865 |
| q32 clifford | 124,160 | 121,000 | 0.975 |
| **Mean ratio** | | | **0.899** |
| Total time | 38.3 s | 20.8 s | |

The earlier checkpoints have mean ratios of 0.932 (`board.pt`) and 0.896
(`board-large.pt`). `board.pt` was 9% larger than the built-in search at 32
qubits, twice the size it was trained on.

### Boards that fail

A proposal fails when the greedy order gets stuck on it or passes the step
limit. Three proposals per circuit, on circuits neither model was trained on:

| Circuits | Failed proposals: `board-large.pt` | `board-fail.pt` | All three failed: `board-large.pt` | `board-fail.pt` |
|---|---:|---:|---:|---:|
| 22 dense (500-1,200 gates), 4 T factories | 45 of 66 | 5 of 66 | 14 | 0 |
| 40 with 10-300 gates, 4 T factories | 18 of 120 | 6 of 120 | 1 | 0 |
| 40 with 10-300 gates, 8 T factories | 31 of 120 | 4 of 120 | 4 | 0 |

The first proposal alone still failed on 2 of the 22 dense circuits, so propose
three. On all 756 held-out circuits the model recognised 65% of the recorded
boards that fail, and wrongly rejected 1.2% of those that pack.

Example: a random 20-qubit, 1,000-gate `clifford` circuit (seed 1) with 4 T
factories. All three of `board-large.pt`'s proposals fail, and the search falls
back to its own boards. With `board-fail.pt` all three pack, and the volume
goes from 109,152 (built-in boards) to 94,354.

## Order model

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

## Limits

* Factory period 10 only. The `scale` comparison uses 2 T factories only.
* Test circuits are random Clifford+T circuits, not real programs. Nothing
  larger than 32 qubits or 1,200 gates was tested.
* Each model was trained once, with one seed.

## Next steps

1. Run the model's orders beside the built-in ones and keep the smallest.
2. Let the searches try roomier boards when every board fails.
3. Test on real circuits, and beyond the sizes trained on.

## Reproducing

```bash
weave-board-eval models/board-fail.pt --set scale
weave-order-eval models/order.pt --data data/orders-medium.jsonl --t-factories 4 --samples 8
```

The first command gives the `scale` table and the second compares the order
model with the built-in orders. The failed-board counts and the comparison with
random orders came from one-off scripts that are not in the repository.
