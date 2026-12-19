# Speeding up packing (for training)

Slow packing makes training slow: the board picker's data needs a board
search per circuit, and the ordering model needs many packs per circuit
(the portfolio, shuffles, and every REINFORCE sample). This plan measures
where the time goes and splits the changes into two kinds:

- **Safe**: the packer gives exactly the same result, faster. These are
  done (below).
- **Result-changing**: faster, but some packings come out different
  (usually a little bigger). These are left for a decision.

## Where the time went

Measured single-threaded on the scale circuits q8, q12 and q16 and on
bench20 (both levels each), with a release build:

| step | time | share |
|---|---|---|
| board search (one per circuit) | 40.9 s | 80% |
| the 6 portfolio orders on the search's board | 9.3 s | 18% |
| volume to JSON | 0.4 s | <1% |
| parsing the diagram | 0.003 s | 0% |

The board search is most of the time. It is many packs, on many boards,
so it speeds up exactly as packing does. Inside `place()`:

- **Routing searches that find nothing: 43%.** 232k of them, and the
  "is anything reachable at all" pre-check rejected 210k. That check
  floods every free cell connected to the spider, which costs as much as
  the real search, only to say no. Most of these were spiders waiting for
  a T: 117k misses, 13.3 s.
- **Routing searches that find a path: 34%.**
- **Finding a first path's start cells: about 15%.** Every cell of the
  router window was scanned for every goal.
- **Asking "does this cell meet a goal?" at every state of every
  search: about 12%.**
- **Checking block colours (`block_types`) after a job made of turns
  only: about 7%.** It is a union-find kept in a `HashMap`.
- Undoing failed jobs (9%), the final checks (`finish`, 1%) and JSON in
  Python (2–7 ms per pack) are small.

## Done: safe speed-ups

Each is exact. A plan check compares, on 39 circuits, a hash of:

- the board search's result, single-threaded (its summary and its
  winner);
- the full volume of every portfolio order on that board;
- the weighted router (`height_weight=1`).

These are the 15 fixtures, the 6 scale circuits q8–q16 and 14 random
circuits, 468 results in all; every one is identical before and after. The
largest circuits, q24 and q32, were compared the same way (all orders, and
the search's board). The Rust and Python test suites pass, the checkers
included.

1. **Goal cells first.** For a wire goal, a new path can only meet the
   goal beside the other spider's cells. For a T goal, it can only meet
   it beside a port tile, from the T's earliest step on. For a column,
   it can only start in the top layer. So each search is given that list
   (`goal_cells`, `top_cells`). If no cell on it is free and accepted,
   the search fails at once, with no flood. (S and fix goals can be met
   beside any lane, so they still flood.)
2. **First-path start cells from the same list**, sorted into cell order,
   so the start states come out in the order the full scan gave them.
3. **"Meets a goal?" asked only on listed cells.** Cells are stamped
   once per search, and every other cell is turned down by one array
   lookup.
4. **`block_types` on a flat array**, with path compression and no
   allocation per lookup, replacing the `HashMap`.
5. A small one: the layer test in the router's inner loops compares cell
   indices instead of dividing.

Result on the same set:

| | before | after | speed-up |
|---|---|---|---|
| board search | 40.9 s | 21 s | 1.9× |
| 6 portfolio orders | 9.3 s | 6.0 s | 1.6× |
| the Python check run (searches and all packs, 39 circuits) | 76 s | 46 s | 1.7× |

On the largest circuits (q24 and q32, five diagrams):

| | before | after | speed-up |
|---|---|---|---|
| board search | 189 s | 84 s | 2.3× |
| 6 portfolio orders | 63 s | 44 s | 1.4× |

## Not done: result-changing options

Each of these makes packing faster at some cost in volume. Each should
be measured on the fixtures and scale circuits before it is used. They
can be switched on for training only (a cheaper teacher for data) and
left off for final compiles.

- **R1. A smaller router window.** Today `3·(w+h)` layers, at least 16.
  Fewer layers means smaller floods and searches. A path that must reach
  further down is then not found, and the spider gets a fresh layer
  instead.
- **R2. A cheaper board search for data generation.** Use 1 finalist
  instead of 3, or the greedy order only in the final round, or stop the
  walk after k steps without improvement. The search is 80% of the time;
  the picker's targets get noisier.
- **R3. Give up sooner on spiders waiting for a T.** A spider whose T
  cannot be taken in the current layers is retried after every job. Skip
  it until a layer is added, or until a port's use changes. This applies
  where it cannot yet be proved hopeless (proved hopeless already costs
  nothing).
- **R4. A bucket queue for weighted routing.** Today a binary heap orders
  `f64` costs. With integer weights, a bucket queue is O(1) per step.
  Ties may break differently, so a few paths change.
- **R5. Tighter step caps in REINFORCE** (`cap_steps`). A sampled order
  that runs long is cut off sooner. This shortens the worst packs and
  does not change the compiler.

Other speed-ups that keep results exact but are larger jobs:

- **S6. A summary-only mode** for `core.place` and `core.search` in
  training loops: skip building the full volume and its JSON. That is
  4–8% of a pack, and more counting Python's `json.loads`.
- **S7. Bidirectional or component-cached reachability** for S and fix
  goals, the floods still left.
- **S8. Parallel data generation is already in place** (process pools).
  On a many-core machine, try the board search with `threads=1` per
  process and more processes. Also, the multi-threaded search shares a
  "volume to beat" between threads, so which losing boards are cut off
  early (and so its candidate list) depends on timing. With `threads=1`
  it is exactly repeatable, which is better for training data.
