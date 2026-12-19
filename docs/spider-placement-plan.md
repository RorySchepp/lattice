# Plan: a spider-first compiler in 3D spacetime

Status: a first version exists (`src/place.rs`, `weave place`, checker
`python/lattice/volume_check.py`, viewer `viz/volume.html`); see "First
version" at the end. Written 2026-12-18 from the design discussion of that
day. It replaces nothing yet: the current compiler (heuristic, fallback,
board search) stays as the baseline and the safety net.

## 1. The idea in one page

Today the compiler works in *actions inside a step*: open a holder, split a
copy, merge legs, close, end the step. Every merge lives in a single time
layer, and a spider is a holder patch plus a scatter of merges and copies.

The new compiler makes **the spider the primitive**:

1. **Order first.** Before anything is placed, fix the order in which
   spiders will be placed. The order must respect the flow (a spider's T
   correction depends on earlier measurements; the diagram already carries
   these constraints as `r10_preds`). Choosing the order is the main
   decision, and later the one a model learns.
2. **Place one spider at a time.** Placing spider *v* means growing one
   connected region of spacetime cells that belongs to *v* alone: a 3D
   Steiner tree that reaches
   - every already-placed neighbour of *v* (one contact per wire),
   - a T port or S source if *v* needs a phase,
   - its input tile at time 0 or its output tile at the end, if it has one,
   - and, if *v* still has neighbours to come, a **column**: *v*'s single
     line running up into the future, waiting for them.
3. **Columns, not stubs.** An unfinished spider owns one column however many
   legs it still owes. A later neighbour attaches anywhere on it; the
   junction is the split. The column carries on from any cell of the new
   contact, so every attachment can also move it. An explicit column move is
   allowed too.
4. **Route backwards in time.** A placement may use free cells anywhere in
   the volume already built (the past), but may only grow the top of the
   volume by the least amount it needs. Work is pulled down into holes the
   earlier placements left, never pushed into future volume.
5. **Every cell belongs to one spider.** When the volume is finished, each
   cell is owned by exactly one spider, each spider is one connected,
   single-basis region with its phase injected inside it, and the boundary
   between two spiders is exactly one Hadamard junction per wire. In the 3D
   viewer each spider is one coherent shape.

Parallelism comes from packing, not from batching: spiders placed one after
another end up side by side in the same time layers whenever their trees fit
into past volume.

**Why it is worth trying.** The current heuristic leaves much of the volume
empty, and most of its holders wait idle:

| Run (heuristic, searched board) | Volume | Cells used by patches or merges | Holder cells with no merge that step |
|---|---|---|---|
| clifford-q3-s1, 7×5×16 | 560 | 47% | 28% of patch cells |
| fusion-q5-s2, 19×5×23 | 2,185 | 53% | 54% |
| scale-q24 fusion, 16×16×973 | 249,088 | 40% | 83% |

Spider 9 in the q5 run is a typical case: opened at step 1, idle until step
11, closed at step 14. Some empty volume is unavoidable (routing needs room,
spiders must wait for their neighbours), so phase 0 measures how much of it
is reachable before anything big is built.

## 2. What stays, what changes

| Stays | Changes |
|---|---|
| Front end (M0): circuit → graph-like ZX diagram + flow | The unit of work: spiders placed in 3D, not actions in a step |
| Diagram data: spiders, wires, phases, `r10_preds`, inputs/outputs | Merges are no longer confined to one layer |
| Volume V = W·H·N as the cost | The slot/lane split of the board becomes optional (any free tile can hold a spider's cells) |
| Board basics: size, dead tiles, T ports, S sources, input/output tiles | A new output format (the owned volume), with its own checker |
| Heuristic + fallback + board search, as the baseline | |
| The deployment rule: run every compiler, check every result, keep the smallest volume | |
| The 3D viewer (it gains a "colour by owner" view of regions) | |

Because the old compiler stays in the wrapper, the new one can only ever
improve results: a circuit where it does worse simply keeps the old result.

## 3. The model, precisely (phase 1 writes this into the spec)

**Volume.** A grid of cells (x, y, t), 0 ≤ x < W, 0 ≤ y < H, 1 ≤ t ≤ N. A
cell is one patch-sized block for one step (d code cycles). Dead tiles are
dead in every layer.

**Ownership and pipes.** Each cell is empty or owned by one spider. Two
face-adjacent cells are connected only if there is a **pipe** between them;
adjacency alone means nothing. A pipe between two cells of the same spider
fuses them. A pipe between cells of different spiders *u* and *v* is a
Hadamard pipe, and is allowed only if *u*–*v* is a wire of the diagram, and
there is exactly one such pipe per wire (two parallel Hadamard edges between
the same spiders would cancel in ZX).

**Spiders.** A spider's cells with their same-owner pipes form one connected
region with one basis. A spider with a phase has one injection point: a pipe
to a T port (T) or an S source (S) at a time the port has stock. An input
spider touches its input tile at t = 1; an output spider touches its output
tile at t = N.

**Time and flow.** The placement order is a compile-time choice; physics only
sees the finished volume. What physics needs:
- a T spider *w* may be injected only after every spider in `r10_preds[w]`
  has been measured out (its region has ended), plus a reaction time;
- after its T injection, *w* needs its S fix decided by the outcome: one more
  S-source contact (or an external fix) at a later time. This is today's fix
  merge, kept as an extra terminal;
- Clifford spiders have no timing constraint beyond their wires: their
  corrections go into the Pauli frame.

**Which block types are physically valid** (boundary orientations of a
cube, which directions a pipe may leave it, what a turn or junction needs)
is the one part not settled here. Phase 1 adopts the standard
block-and-pipe rules of lattice-surgery pipe diagrams, checks them against
the literature, and records them in the spec. If a rule forbids something
the router wants (for example a T-junction in a particular orientation),
the router's moves are restricted accordingly; nothing else in the plan
changes.

**Cost.** Unchanged: V = W·H·N, where N is the top of the volume.

## 4. Phases

Each phase ends with a check and a number; each has a go/no-go before the
next.

### Phase 0: measure the opportunity (about half a day)

- A script over heuristic schedules of the 43-circuit sweep: used versus
  empty cells, idle holder cells, and a lower bound on N if every idle
  holder cell could be removed (spiders opened just in time).
- A rough upper bound on the gain from backward routing: for each merge,
  the earliest layer where its region was free and its terminals existed.
- **Go/no-go:** go on if the reachable saving is worth more than about 15%
  of volume on mid-size circuits.

A cheap side result: if "open spiders later" alone recovers much of the
idle volume, that change goes into the current heuristic straight away.

### Phase 1: write the model into the spec (1 day)

Section 3 above, made exact: cell and pipe types, validity rules, junctions,
injection, fixes, inputs and outputs, the flow constraint as a time
constraint, the cost. Includes worked examples drawn by hand (a 3-spider
line, a T spider with its fix, a column moved by an attachment).

### Phase 2: the checker first (2–3 days)

Before any compiler, a checker for the new format, sharing no code with the
compiler, as M5 did:

1. **Structure:** every cell owned once; every spider one connected
   single-basis region; exactly one Hadamard pipe per wire and none
   elsewhere between spiders; every phase injected once; inputs and outputs
   in place; block validity rules hold.
2. **Time:** port stock and rates respected; T injections after their flow
   predecessors end; fixes after their T.
3. **Meaning:** rebuild a ZX diagram from the volume (one spider per cell,
   pipes as edges), fuse it with PyZX and compare with the input diagram:
   by tensor for small circuits, by graph comparison after fusion for large
   ones (cheap, because ownership says which cells fuse into which spider).
4. **Mutation tests:** hand-broken volumes (a duplicated junction, a split
   region, a T injected too early, a missing fix), each rejected for the
   right reason.

Output format: JSON with the board, the diagram, and per spider its cells,
pipes, injection and junctions. The 3D viewer reads it (colour by owner).

### Phase 3: the volume engine (3–4 days, Rust)

- Volume storage: per-layer bit sets for occupancy, an owner array, pipe
  flags; layers added on demand as N grows.
- Per spider: its region, its live column (if any), its remaining
  neighbours.
- `place(v, tree)`: validate against the rules of section 3, apply, record
  undo. `unplace` for search.
- Column bookkeeping: when the top of the volume rises, every live column
  extends up by one layer; this is the cost of waiting, and it is where idle
  volume will now show up.
- Speed target in the spirit of the current spec: placing a spider on a
  40-qubit, 1,000-gate circuit in well under a millisecond on average.

### Phase 4: the router, a 3D group Steiner tree (1 week)

For spider *v*, the terminals are groups of cells: "any cell of neighbour
*u*'s region where a Hadamard pipe may attach", "the T port at a time with
stock and after the flow predecessors", "the input tile at t = 1", and so
on. Finding a cheap tree touching one cell of every group is the group
Steiner tree problem.

- **First version:** the shortest-path heuristic. Start from the most
  constrained terminal; repeatedly run Dijkstra from the current tree to the
  nearest unconnected group and add the path. Costs: free cell in the past =
  1; a cell that raises the top of the volume = a large cost (the
  backward-only rule as a price, with a hard ban as an option); cells next
  to other spiders' columns slightly dearer (keep their room).
- **The column:** if *v* has neighbours left, the tree must also leave a
  column going up from one of its cells. Pick the cell nearest to where
  those neighbours are likely to be placed (centre of mass of their
  placed neighbours, if any).
- **Improvement:** re-route each terminal path with the rest of the tree
  fixed, keep it if cheaper; stop after a fixed budget.
- **The guaranteed fallback:** if no tree is found within the built volume,
  add one fresh layer on top and route there. On boards of the current
  family (columns kept on slot tiles, lanes free) a fresh layer always
  succeeds, which is today's model as a special case. So the new compiler
  can always finish.

### Phase 5: the order, hand-written first (3–4 days)

- A valid order is a linear extension of the flow order. Any order works;
  good orders keep few columns alive at once (the number of live columns at
  any moment is the *vertex separation* of the order, a known graph
  measure with good heuristics) and place constrained spiders early (T
  spiders near ports, high-degree spiders).
- Baselines to compare: flow order as given; a greedy that picks next the
  allowed spider with most placed neighbours (closes columns fastest); a
  vertex-separation heuristic. A small beam search over orders on small
  circuits shows how much the order matters.

### Phase 6: compile, check, compare (2–3 days)

- `weave place diagram.json --board …` → volume JSON, checked by phase 2's
  checker, shown in the 3D viewer.
- Added to the deployment wrapper and the board search (the board family may
  gain plain rectangles without slots and lanes).
- The 43-circuit sweep: volume, N, used fraction, compile time against the
  heuristic. Report as a new section of the performance dashboard.
- **Go/no-go:** go on to the learned parts only if the hand-written order
  and router already beat the heuristic on mid-size circuits, or phase 0
  showed a clear remaining gap that a better order should close.

### Phase 7: learned parts (later; this is where M7 and M8 come back)

- **Ordering model.** A graph network over the diagram picks the next
  spider among those the flow allows (masked, so every choice is legal).
  Reward −V at the end. First imitate the best hand-written order, then
  improve with PPO, as in the spec's learning plan.
- **Router guidance.** Keep the Steiner search (it never produces an
  illegal path); a small network over the volume predicts which cells will
  be contested later, and those predictions become extra cell costs.
- **Column moves.** Offered to the model as an explicit action ("move *v*'s
  column towards …"), priced in cells.
- The M7 learning interface is then built for this compiler, not the
  step-based one: the environment's action is "place spider *v*" (plus
  optional column moves), its observation the diagram graph plus the
  volume near the frontier.

## 5. Risks and open questions

| Risk | What happens if it bites | How the plan handles it |
|---|---|---|
| Block validity rules forbid shapes the router needs | Fewer legal trees; less packing | Phase 1 settles the rules before code; the router takes them as constraints |
| Group Steiner trees in 3D are slow | Compile time grows | Shortest-path heuristic first; bounded improvement; search only near the frontier |
| Live columns eat the board | Many spiders waiting at once fill the area | Orders with low vertex separation; column moves; bigger boards from the search |
| Flow timing (T after predecessors, fixes after T) blocks backward routing for T spiders | Less gain on T-heavy circuits | Measured in phase 0; Clifford spiders (the majority after the Clifford ZX level) are free of it |
| The new format's checker misses a physical rule | Wrong schedules look valid | Checker written before the compiler, independent code, mutation tests, tensor comparison on small circuits |
| Gain smaller than hoped | Effort for little | Phase 0 and phase 6 go/no-go points; the old compiler stays in the wrapper either way |

Open questions for later:
- Should a spider be allowed to split into two same-phase pieces (ZX
  unfusion) when it is too big to place in one go? It makes high-degree
  spiders easier to pack at the price of an extra wire.
- One spider per placement (as decided) or occasional pairs? One at a time
  keeps the model and router simple; parallelism comes from packing.
- Does the board search need its own family for this compiler (no slots,
  just a rectangle with ports), or does the current family serve?

## 6. Order of work and rough size

| Phase | What | Size |
|---|---|---|
| 0 | Measure the opportunity | ½ day |
| 1 | The model in the spec | 1 day |
| 2 | Checker + mutation tests | 2–3 days |
| 3 | Volume engine | 3–4 days |
| 4 | 3D group Steiner router | ~1 week |
| 5 | Hand-written orders | 3–4 days |
| 6 | Compile, check, compare, dashboard | 2–3 days |
| 7 | Learned order and router guidance | later (with M7/M8) |

About four weeks of focused work to a measured, checked, hand-written
version, with two points (after phases 0 and 6) to stop cheaply if the gain
is not there.

## 7. First version (2026-12-18)

Built ahead of phases 0 and 1, to see the shape of the gain. Spiders may be
split (the open question of section 5, answered yes in the simplest form).

**What it does.**
- Volume: cells `(x, y, t)` with an owner each; pipes between same-owner
  cells in any direction; one Hadamard pipe per wire, spatial only.
- Inputs start as a column on their input tile at t = 1. Output spiders
  keep a column on their output tile to the end.
- A job grows one spider: shortest-path heuristic (repeated breadth-first
  search from the spider's cells to the nearest unmet goal) over free cells
  in the last `3 (W + H)` layers, past included. Goals: a cell touching each
  placed neighbour; a T port with stock at a step after every R10
  predecessor has ended, then an S source at a later step (the fix); an S
  source for an S spider; a column on a slot at the top while the spider
  owes anything (neighbours not yet placed, a phase, R13 predecessors still
  open, or its output).
- **Splitting:** a goal that cannot be reached is deferred; the spider keeps
  its column and a later *link* job joins it (when the volume allows, or
  forced in a fresh layer).
- The top rises by one layer only when a job cannot finish; the job is then
  routed in the new layer alone.
- Closing a spider trims its column down to the latest end of its R13
  predecessors; a neighbour whose last wire a job realises closes within
  that job, so its column tile is free for the new spider's column.
- Order portfolio: column-aware greedy (fewest live columns after the
  placement), frontier (most placed neighbours), diagram order, and three
  shuffles; the smallest volume wins. When half the slots hold live columns,
  waiting links go before placements that open new columns.

**Checker** (`python -m lattice_weave.volume_check`): ownership and bounds, each
spider one connected region, exactly one Hadamard pipe per wire between
touching cells of its spiders, one T / S / fix per spider as its phase
needs, fix after T, T port stock and one S state per source per step,
inputs at step 1, outputs at step N, R10 (T after predecessors end) and R13
(ends in order), volume = W·H·N. Mutation tests in
`python/tests/test_volume_check.py`.

**Results** on the 43 test circuits, each on the board the quick search
picks for the heuristic: all finish and pass the checker; volume is 31% to
91% below the heuristic's (median about 55%). Fusion-level scale circuits
gain most (q24: 973 steps → 112; q40: 1,813 → 162); Clifford-level ones
about 50%. Placement takes 0.01 s on the small fixtures, 3–24 s on the
24–40 qubit circuits for the six orders.

**Not yet modelled** (so the comparison favours the placement):
- Block validity rules (phase 1): done since, see section 8.
- Port reaction time beyond one step; magic-state factories other than
  through the port's stock rule.
- A board family for this compiler (it runs on the heuristic's boards).

**Next, in order:** phase 0's measurement (now partly answered by these
numbers), phase 1's block rules in the checker and then the router, then
better orders and router improvement passes.

## 8. Block rules (2026-12-19)

The first version's relaxed model is gone: the router and the checker now
use the block rules (TQEC-style).

**The rules.** Each cell is a block with three letters (X or Z) for its x,
y and t boundaries, not all equal; the letter that appears once marks the
odd axis, and no link (pipe, wire, injection, input, output) leaves along
it. A plain pipe joins blocks whose letters agree on the two axes across
it; a Hadamard pipe joins blocks whose letters there are swapped. A block is
a spider of its majority letter. Qubit patches have X boundaries on their x
faces, which fixes the orientation at inputs and outputs: a boundary link
is plain if the cell's (x, y) letters are (X, Z), Hadamard if (Z, X).
Diagram wires keep their Hadamard flag (173 of the fixtures' wires are
plain).

**How the router keeps them.** One bit per link says which of the two axes
across it carries the X boundary. A straight cell keeps it; a turn changes
it by a fixed amount (only x–t turns flip it); a junction (three or more
links, on two axes) pins every link's X boundary to the junction's normal;
a Hadamard pipe flips it; inputs and outputs pin it to their flag; leaves,
injections and live column tops leave it free. So constraints only run
along chains of two-link cells. Each new path is found by a breadth-first
search over (cell, incoming axis, frame), started from the links its tree
may add and accepted where the far end agrees; a cell-only pass first
checks that a goal is reachable at all. Each job is then checked on the
cells it touched (cycles through other spiders' pipes) and undone if a rule
fails. At the end a parity union-find over all links fixes every frame and
reads off each block's letters, choosing free ones so that every spider
keeps a Z block.

**Consequences.** One layer cannot change a frame (turns inside a layer
keep it), so the fresh-layer fallback routes in two, then three layers,
and from the second try a column may be cut back and come round another
way. A column whose frame is pinned can branch along one axis only, so
during a job a non-output column top may turn into the path when another
column tile is free. When a board leaves no room at all (fusion q3-s1 on
its searched 4×7 board), `weave place` tries the search's other
finalists.

**Checker.** Blocks: types valid, no link on an odd axis, letters across
every pipe and wire, three-axis cells; without types it reports whether
any valid assignment exists. Meaning: the volume read as a ZX diagram
(blocks as spiders, injections as phase states, X blocks with two links
removed as identities, plain-connected Z blocks fused) must be the input
diagram with its plain wires fused: one spider per group, one Hadamard
edge per Hadamard wire, the right boundary edges. Mutation tests cover
each rule.

**Results** (43 circuits, all pass): median 50% below the heuristic (was
55% relaxed; the rules cost a median 7% of volume, at most about twice on
a few tiny circuits). The largest circuit takes 30 s for six orders (24 s
relaxed).

## 9. Not cornering itself (2026-12-19)

Before this, one fixture (fusion q3-s1) only placed on the search's second
finalist, and random orders failed on 37 of 600 runs (20 orders on each of
30 searched boards). What fixed it, in order of effect:

- **Idle ports are lanes.** A T port or S source tile may hold a spider's
  cell in any layer it gives no state in (the volume checker allows the
  same). On small boards the ports had cut the lanes in two. Alone, this
  placed fusion q3-s1 on the searched board (364, was 420 on the second
  finalist).
- **Output tiles keep their +t link.** An output spider's route could pass
  through its own output tile at the top layer, leaving no legal way up to
  the output. Now a path may end there or branch off it once, never pass
  through. A related bug: the "any room left?" test counted the failed
  attempt's own cells as taken, so the job gave up instead of retrying in
  fresh layers.
- **Turn-only spiders.** A spider made only of two-legged turns can have
  every block forced to X type by its neighbours' frames (a phase-free
  spider joining two Hadamard wires at a right angle), leaving no Z block.
  When a spider finishes and is all turns, the block types are solved at
  once and the grow is undone if it has none. For output spiders, which
  stay open, trimming the empty top layers can cause the same; finish then
  puts one layer back (a straight column block is always Z).
- **Lane columns.** When no slot is free, a waiting spider's column may sit
  on a lane tile whose loss keeps the lanes (ports and sources included)
  connected and touching every slot and live column. Any two of them can
  still be joined in a fresh layer.

What is still not guaranteed: the number of spiders waiting at once must
fit the slots plus such lane tiles. When it does not (tiny boards whose
slots are all input and output tiles), a single order can still get stuck;
the portfolio of orders, then the search's other finalist boards, cover
that, and the error says the board is too small. Results: 0 of 1800 random
orders failed on the searched boards, 0 of 900 random boards with all
orders, 6 to 7 of 900 with one fixed order. The 43-fixture sweep: all on
the searched board, median 54% below the heuristic, same median volume as
before against the previous placement (individual circuits -33% to +20%),
slowest 49 s (orders that used to fail now finish).
