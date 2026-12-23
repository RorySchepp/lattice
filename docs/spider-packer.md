# The spider packer

How Lattice Weave turns a ZX diagram into a packed volume of lattice
surgery. Code: `python/lattice_weave/single.py` (order and board),
`crates/lattice-weave/src/onepass/` (the packer), `fresh.rs` (the route
proof), `guarantee.rs` (orders and widths), `generate.rs` and `board.rs`
(boards); the checker is `python/lattice_weave/volume_check.py`.

## 1. The idea

The spider is the primitive. The packer takes one spider at a time, in an
order fixed beforehand, and grows one connected region of spacetime cells that
belongs to it alone. The region reaches

- a cell touching each neighbour (one pipe per wire),
- a T port (then, for the fix, an S state) or an S state if the spider has
  a phase,
- its input tile at step 1, or a slot at the last step for an output,
- and, while the spider still owes something, a **column**: one line of
  cells on a slot running up without end, where later neighbours attach.

Paths may use free cells anywhere in the volume already built, so work sinks
into the holes earlier spiders left. The cost is the volume
V = (W·H + 15·F)·N: the board's tiles and 15 for each of its F T factories,
times the steps.

## 2. The model

**Volume.** Cells (x, y, t), 0 ≤ x < W, 0 ≤ y < H, 1 ≤ t ≤ N, one
patch-sized block for one step. Dead tiles hold no cells.

**Ownership and pipes.** Each cell is empty or owned by one spider. Two
face-adjacent cells are joined only by a pipe. A pipe between cells of one
spider fuses them; between two spiders it stands for their wire, and there
is exactly one per wire, within one step.

**Time and flow.** A T spider's T state is injected only after every spider
in its R10 predecessors has ended; its S fix is taken at a later step (with free T states, off the board: see `free_t` in
[`formats.md`](formats.md)). A spider ends no earlier than its R13 predecessors. Clifford
corrections go into the Pauli frame.

**Factories.** A T port is a lane tile on the board's edge, fed by a
factory off the board beyond it. A factory holds one T state: empty at the start, full `period`
steps (default 10) after it was last emptied. An S state is made in one step in
a free lane cell beside the spider that takes it; that cell holds only the
state in that step. A port tile is a lane except in a step it hands a state
over.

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
a Hadamard pipe flips it, inputs and outputs pin it. The search knows the
exact frame of every link: a union-find with parity over the spiders, where a
spider with a junction, an input or an output is fixed and any other is a
chain free up to one flip. So it never returns a route the rules forbid;
`python/tests/test_onepass.py` has the checker confirm it.

## 4. Order, width and board

A spider is open from its placement until every neighbour is placed, every
R13 predecessor has closed and, for a T spider, every R10 predecessor has
closed. Every open spider needs a slot, outputs to the end (input tiles are
slots after step 1). The most spiders an order holds open at once is its
**width**.

Usually a board needs just that many slots. When every slot is taken, a new
spider can **start on a lane**: it stands on a lane tile, joins its placed
neighbours there, and then either

- closes, if that was all it had to do, or
- moves to the slot of a neighbour that waited only for their wire and is now
  done.

Nothing else is routed meanwhile, so the lanes are free again afterwards.
`fresh::lane_spots` finds the lane tiles from which every slot, a T port and an
S state can be reached whatever the slots hold; `core.order_slots` counts the
slots an order needs (at most its width plus one). A board that small is offered
only if it has such a tile. So the hub of a Bernstein-Vazirani or
Deutsch-Jozsa circuit on 16 qubits fits a 7 x 7 board, in two steps.

Boards come from one family: slot columns and rows (each `single` or
`paired`) with lanes between, and the T ports spread around the board's edge.
Every family board with one to three times the needed slots is a candidate,
with 1, 2, 4, 8 or 16 T factories. The order is greedy: inputs first, then the
spider that adds the fewest open spiders. The board network
(`docs/board-net.md`) reads the diagram and that order, predicts each board's
volume, and the smallest is taken.

Two things are left to the board choice rather than fixed by the circuit:

- **Inputs** can go on any slots (`board_model/inputs.py`): they are spread
  apart, with qubits that interact early near each other.
- **Outputs** are free: an output spider's column is like any other until its
  work is done; then its patch is turned to the orientation the output needs,
  on its own slot or another one, and stays there. The schedule's board records
  the tile.

## 5. The one-pass packer

`onepass/` builds the volume with four operations, each a single search
that cannot come back empty:

- **open** a spider: a wire from a placed neighbour, on to a free slot,
  where its column starts and stands upwards without end;
- **connect** two open spiders by a wire, either of them growing towards the
  other (so one with many wires can spread out and take several in a step);
- **take** a T, its S fix or an S state, or **turn** an output;
- **close** a spider that owes nothing, cutting off what no link needs.

An S fix goes in only after every result that can turn its T around: those of
the T's own route and column, and those of the spiders that come before it in
the flow, up to the step each of them is last measured in.

A search sees the built volume and 10 empty layers above it, and ranks
routes by new layers first and length second, so a new layer is used
only when nothing below has room. What fits goes first; when nothing does,
of the waiting operations the cheapest of those that need the fewest new
layers goes (the first 8 with one, spiders nearest to closing first).

Before a layer is added, a column may **step aside**: it goes on to another free
slot, through cells already built, if a waiting operation then fits without a
new layer. The spider keeps what it has joined; only the loose top of its
column, which nothing is joined to yet, stands somewhere else. The first column
for which this works is moved, and none is moved otherwise.

**Always finishes**, from three facts:

1. *A route exists.* Columns stand on slots and never on lanes, so the empty
   layers are those of section 6. If a search ever came back empty the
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

## 6. The route proof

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
  boards and passes it to the checker (section 8), which shares no code with
  the router.
- It is a proof per board, by trying every case, and takes under a second
  for 256 slots, so it can run on the board to be packed whatever its size
  (`core.fresh_needs`); one that fails names the case.

## 7. The volume

`volume.rs` holds the result and writes it as a `lattice-schedule`
(`docs/formats.md`); `schedule.py` adds the instructions.

## 8. The checker

`weave-check` (Python, no code shared with the packer) checks a schedule's
volume: ownership and bounds, each spider one connected region, exactly one
pipe per wire with the wire's Hadamard flag, one T / S / fix per spider as
its phase needs, the fix after the T, factory timing and one S state per
source per step, inputs at step 1 and outputs at step N, R10 and R13, the
block rules, and the meaning (the volume read as a ZX diagram equals the
input diagram). `weave-replay` runs the schedule's instructions on a state
vector against the source circuit; `weave-verify` proves them for every
measurement result (`docs/formats.md`). Mutation tests cover each rule.

## 9. Open points

- Reaction time beyond one step: a result is taken to be known in the next
  step.
- Factory shape and placement are fixed by the family (strips above and
  below); factories elsewhere on the board are not tried.
