# The spider packer

How Lattice Weave turns a ZX diagram into a packed volume of lattice
surgery, as it works now. Code: `crates/lattice-weave/src/place.rs` (the
packer), `search.rs` (the board search), `generate.rs` and `board.rs`
(boards); the checker is `python/lattice_weave/volume_check.py`.

## 1. The idea

The spider is the primitive. The packer takes one spider at a time, in an
order, and grows one connected region of spacetime cells that belongs to it
alone: a 3D Steiner tree that reaches

- a cell touching each already-placed neighbour (one pipe per wire),
- a T port (then, for the fix, an S state) or an S state if the spider has
  a phase; an S state is made in a free lane cell beside the spider, in the
  step it is taken, so it needs no board feature,
- its input tile at step 1, or its output tile at the last step,
- and, while the spider still owes something, a **column**: one line of
  cells running up to the top of the volume, where later neighbours attach.

Paths may use free cells anywhere in the volume already built, so work is
pulled down into the holes earlier spiders left; the top of the volume rises
only when a spider cannot be placed otherwise. Parallelism comes from this
packing: spiders placed one after another end up side by side in the same
layers. The cost is the volume V = (W·H + 15·F)·N: the board's tiles and 15 for
each of its F T factories, times the steps.

## 2. The model

**Volume.** Cells (x, y, t), 0 ≤ x < W, 0 ≤ y < H, 1 ≤ t ≤ N, one
patch-sized block for one step. Dead tiles hold no cells.

**Ownership and pipes.** Each cell is empty or owned by one spider. Two
face-adjacent cells are joined only by a pipe. A pipe between cells of one
spider fuses them; between two spiders it stands for their wire, and there
is exactly one per wire, within one step.

**Time and flow.** A T spider's T state is injected only after every spider
in its R10 predecessors has ended; its S fix is taken at a later step. A spider ends no earlier than its R13 predecessors. Clifford
corrections go into the Pauli frame.

**Factories.** A T port is a lane tile on the board's edge, fed by a
factory off the board beyond it. A factory holds one T state: empty at the start, full `period`
steps (default 10) after it was last emptied. An S state is made in one step in
a free lane cell beside the spider that takes it; that cell holds only the
state in that step. A port tile is a lane except in a step it hands a state
over. The router joins a spider's S state last, after its wires and T, so
the cell it takes cannot block the spider's way to its other goals.

## 3. Block rules

Each cell is a block with three letters (X or Z) for its x, y and t
boundaries, not all equal; the letter that appears once marks the odd axis,
and no link (pipe, wire, injection, input, output) leaves along it. A plain
pipe joins blocks whose letters agree on the two axes across it; a Hadamard
pipe joins blocks whose letters there are swapped. A block is a spider of
its majority letter. Qubit patches have X boundaries on their x faces,
which fixes the orientation at inputs and outputs.

The router keeps one bit per link: which of the two axes across it carries
the X boundary. A straight cell keeps it, a turn changes it by a fixed
amount (only x–t turns flip it), a junction pins every link to its normal,
a Hadamard pipe flips it, inputs and outputs pin it. Paths are found by
breadth-first search over (cell, incoming axis, frame), accepted where the
far end agrees. Each job is checked on the cells it touched and undone if a
rule fails; at the end a parity union-find over all links fixes every frame
and reads off each block's letters, so that every spider keeps a Z block.

## 4. Placing a spider

- Inputs start as columns on their input tiles at step 1; output spiders
  keep a column on their output tile to the end.
- A **job** grows one spider over the free cells of the last `3 (W + H)`
  layers (at least 16), past included: repeated searches from the spider's
  cells to the nearest unmet goal.
- **Splitting.** A goal that cannot be reached is deferred: the spider keeps
  its column and a later *link* job joins it.
- When a job cannot finish, the top rises by one layer and the job is
  routed in fresh layers (two, then three: one layer cannot change a frame).
- **Weighted routing** (`route_costs`, the only router; the default weights
  are `models/route/route-big.json`, built into the packer as
  `DEFAULT_ROUTE_COSTS`; `--route-costs FILE` on `weave place` and `weave
  bench` for others, all zeros for every built cell alike): the searches are Dijkstra searches
  where a built cell costs `max(0.05, 1 + Σ θᵢ·fᵢ)` over the features in
  `ROUTE_FEATURES` (each `0..=1`; the first is the cell's height above the
  oldest layer the search sees, so a positive weight sinks work into old
  layers). When the top rises for a job, the retry first searches the
  whole window with cells of the new layers priced at one more than any
  path through built cells can cost (the window's cells times the highest
  built price), so a new cell is used only where the built volume has no
  way through; failing that, the plain retry in the fresh layers. The
  weights come from `weave-route-tune` (README).
- Closing a spider trims its column down to the latest end of its R13
  predecessors; a neighbour whose last wire a job makes closes in that job,
  freeing its column tile.
- When half the slots hold live columns, waiting links go before
  placements that open new columns.

**Not cornering itself.** Idle ports are lanes; an output tile keeps its +t
link; every spider keeps a cell that is not a two-legged turn (a spider
made only of turns keeps its column until it grows a straight cell, and
trims never remove the last such cell), so it always has a Z block; when no slot is free a waiting column may sit on a lane whose loss
keeps the lanes connected. What is not guaranteed: the spiders waiting at
once must fit the slots plus such lanes. On a board too small for that an
order can get stuck; the portfolio and the board search cover it.

## 5. Orders

The order is the main decision. The portfolio packs with six orders and
keeps the smallest volume: **greedy** (fewest live columns after the
placement, then most placed neighbours), **frontier** (most placed
neighbours minus unplaced ones), **index** (the front end's time order) and
three **shuffled** greedy orders. Each earns its place: on the 32 fixtures
greedy wins 12, index 8, the shuffles 10, frontier 2 (`weave bench`).

A **learned** order (`Order::Learned`, `order="learned"` with
`step_weights`) scores every waiting spider before each placement from the
current state, a weighted sum of `STEP_FEATURES`, and takes the lowest; its
weights come from `weave-route-tune --what step` (README).

A **given** order (`Order::Given`, `core.place(..., given=[...])`) is a
priority list of spider ids, first tried first. It is the action space for
a learned ordering policy: the packer stays the same, the policy chooses
the list, and the reward is −V (or a failure).

**Fixed qubits.** The front end moves each qubit's boundary past
phase-0 spiders that only pass it on, so a qubit line that does nothing
ends as one spider holding both its input and its output (and a qubit whose
input and output differ by a Hadamard keeps a separate output spider, since
a fixed patch cannot turn). Such a qubit can have one fixed tile: its
output on its input tile, its spider a column there from the first step to
the last, which other spiders join. The board search tries boards with
fixed qubits and without (`fixed` in its candidates) and keeps the smaller
volume. In Bernstein-Vazirani and Deutsch-Jozsa circuits most qubits only
pass through, and the volumes fall 4-19 times.

## 6. Boards and the board search

Boards come from one family: a core of slot columns and lane rows (each
`single` or `paired`), inputs on the left, outputs on the right, and the T ports spread around
the board's edge (lane tiles only). The search takes the number of T factories as an input;
`--t-factories auto` (the default) runs it at several counts and keeps the smallest volume.

The board search picks the size and slot patterns by packing. It starts from the smallest near-square boards for each
pattern pair, packs them greedily, and walks to neighbours (one more or one
fewer slot column or slot row) while that lowers the volume; a board that
cannot beat the best so far is pruned by its step limit. The best three get
every order.

## 6a. The pass that always finishes

`core.safe_compile` (`weave place --safe`, and the fallback of every
compile whose board search finds nothing) packs in a way that does not get
stuck (`PlaceOptions::one_pass`, `guarantee.rs`):

1. **One order, fixed first**: `greedy_order`, from the graph alone (inputs
   first, then the spider that adds the fewest open spiders).
2. **Its width**: the most spiders it holds open at one placement. A spider
   is open from its placement until every neighbour is placed, every R13
   predecessor has closed and, for a T spider, every R10 predecessor has
   closed. Every open spider needs a slot, outputs to the end (input tiles
   are slots after step 1).
3. **Boards with enough slots**: per slot pattern pair, the smallest board
   with the width's slots plus one, and the same at
   1.5, 2 and 3 times that, each with 1, 2, 4 and 8 T factories when the
   count is `auto`; all packed at once, the smallest volume kept.
4. **One pass** (`onepass.rs`, section 6c): spiders go strictly in the
   order, each operation is one search, and nothing is undone.
5. **Input layout**: any slots can hold the inputs
   (`board_model/inputs.py`). The GUI's single pass spreads them apart, with
   qubits that interact early near each other, or packs every layout and
   keeps the best; `core.safe_compile` keeps the family's, on the left.
6. **Free outputs**: these boards list no output tiles. An output spider's
   column is like any other until its work is done; then its patch is turned
   to the orientation the output needs, on its own slot or another one, and
   it stays there. The schedule's board records the tile.

## 6b. The route proof

`fresh.rs` settles the one step a pass without retries has to rely on: from
an open spider's column, through empty layers above the board, **every
connection has a route**. `fresh::needs` tries every case on a board with a
column on every slot, the most crowded a layer can be: every ordered pair of
slots, both orientations at each end, plain and Hadamard wires, and from
every slot an S state, a T port and an output's turn. On every family board
up to 7 x 7 slots (507 boards, 0 to 16 T factories) a plain wire, a T and an
S need 1 empty layer, a Hadamard wire and a turn 3 (`tests/fresh.rs`).

- A route found with every slot taken stays free when fewer are.
- A side link of a column always has frame 0, so its orientation only picks
  the sides it joins on; other links the column has do not matter.
- `python/tests/test_fresh.py` makes a whole schedule of each case on 12
  boards and passes it to the checker (section 7), which shares no code with
  the router.
- It is a proof per board, by trying every case, and takes under a second
  for 256 slots, so it can run on the board to be packed whatever its size
  (`core.fresh_needs`); one that fails names the case.

## 6c. The one-pass packer

`onepass.rs` builds the volume with four operations, each a single search
that cannot come back empty:

- **open** a spider: a wire from a placed neighbour, on to a free slot,
  where its column starts and stands upwards without end;
- **connect** two open spiders by a wire;
- **take** a T, its S fix or an S state, or **turn** an output;
- **close** a spider that owes nothing, cutting off what no link needs.

A search sees the built volume and 10 empty layers above it, and ranks
routes by new layers first and cell costs second, so a new layer is used
only when nothing below has room. What fits goes first; when nothing does,
of the waiting operations the cheapest of those that need the fewest new
layers goes (the first 8 with one, spiders nearest to closing first).

**Always finishes**, from three facts:

1. *A route exists.* Columns stand on slots and never on lanes, so the empty
   layers are those of section 6b. If a search ever came back empty the
   proof's route would be taken; the packer runs the proof on its board
   first and refuses one without routes.
2. *A slot is free.* The order's width bounds the spiders still waiting for
   one not yet placed; the board has one slot more, for the new spider
   beside the neighbours it lets close. T factories refill and T states wait
   only on spiders that close earlier in the flow.
3. *It ends.* Every operation uses up a spider, a wire, a state, a turn or a
   close, and none is undone.

Fact 1 is checked case by case; 2 and 3 are arguments, tested by
`tests/onepass.rs`: 3,360 packs (33,248 in the long version), greedy and
random orders, half on boards with the fewest slots that hold the order and
half on twice that, with searched routes and with the proof's routes only
(`proof_only`).

**Blocks are right by construction.** The search knows the exact frame
of every link (a union-find with parity over the spiders; a spider with a
junction, an input or an output is fixed, any other is a chain free up to
one flip), so it never returns a route the block rules forbid.
`python/tests/test_onepass.py` has the checker confirm it.

Against the rules it replaced (the ordinary packer made to wait and go up
into fresh layers, since removed), same boards and orders: 4.4% less volume
(geometric mean, 52 circuits not used to tune it; dense 7.8%, long 7.7%,
medium 3.1% less, small 1.2% more), about 1.2 times the time. Boards that
miss the safety criterion still go to the ordinary packer (sections 4, 5).

## 7. The checker

`weave-check` (Python, no code shared with the packer) checks a schedule's
volume: ownership and bounds, each spider one connected region, exactly one
pipe per wire with the wire's Hadamard flag, one T / S / fix per spider as
its phase needs, the fix after the T, factory timing and one S state per
source per step, inputs at step 1 and outputs at step N, R10 and R13, the
block rules, and the meaning (the volume read as a ZX diagram equals the
input diagram). `weave-replay` runs the schedule's instructions on a state
vector against the source circuit. Mutation tests cover each rule.

## 8. For learning

The Rust core is a Python extension (`lattice_weave._core`, built by
`pip install -e .`) with JSON in and out and the GIL released, so a
training loop calls `core.place(diagram, board, given=order,
instructions=False)` many times without files or processes. The natural
next steps: an ordering policy (a graph network over the diagram picking
the next spider, masked to legal choices, reward −V), then a board policy
over the search's parameters, then router guidance as cell costs.

## 9. Open points

- Port reaction time beyond one step; other measurement outcomes and their
  Pauli-frame corrections in the schedule.
- Factory shape and placement are fixed by the family (strips above and
  below); factories elsewhere on the board are not tried.
