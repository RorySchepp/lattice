# Plan: placement that never jams and never undoes

Status: plan, nothing built yet. It builds on the weighted router
(`route_costs`, `docs/spider-packer.md` §4), which is on `main`.

## 1. What is asked

1. **The past is cheap.** A cell costs less the further it is below the
   frontier, so work sinks into old free space instead of raising the top.
2. **No undo.** Every job succeeds the first time it runs. The weighting and
   the rules guarantee it, not a try-then-roll-back loop.
3. **Columns always reach the frontier.** Every open spider keeps a column up
   to the current top, so it can always be reached. When the spider closes,
   the unused upper part of its column is cut off and freed.
4. **Columns are priced in the search.** Attaching low on a column lets more of
   it be cut off at close, so the search must see that cost: the column cells
   a path forces the spider to keep count as part of that path's cost.
5. **The layer above the frontier is a last resort.** Its cells cost more than
   any route through the built volume, so it is used only where today's
   fallback would be used. This part is done.

## 2. Where the packer undoes or fails today

From `crates/lattice-weave/src/place.rs`:

| Where | Why | What happens |
|---|---|---|
| `grow_in`: column step | `NoColumn`: no column tile reachable at the top | undo, then `place` raises the top and retries (up to 3 times) |
| `grow_in`: column step | `NoRoom`: every column tile at the top is taken | undo; the spider is not placed now |
| `grow_in`: final check | `Blocks`: a touched cell breaks the block rules. Paths are checked as chains, so a loop through other spiders can fix a frame the search did not see. Also: a spider made only of turns has no Z block | undo, then retry |
| `place` | three raises still fail | the spider waits; `run` tries others |
| `run` | nothing progresses for `4 + period` layers | **the order fails** ("stuck … board too small for this order"); the portfolio and the board search cover it |

Columns to the frontier (item 3) mostly exist already: `raise` grows every
live column into the new layer, and `close` trims a column down to the latest
end of its R13 predecessors. What is missing is any guarantee. A column can
be boxed in, the board can run out of column tiles, and frames are checked
after the fact.

So "never jam" has four separate causes to remove:

- **A. Frames found wrong afterwards** (`Blocks`).
- **B. A goal or column unreachable** (`NoColumn`).
- **C. Too many open spiders for the column tiles** (`NoRoom`, then "stuck").
- **D. Resources that are not ready**: a T factory still refilling, no free
  lane cell for an S state. These are waits, not jams, as long as the spider
  stays reachable while it waits.

## 3. Design

### 3.1 The invariant

Between any two jobs:

> **(I)** Every open spider owns a column whose top cell is in the frontier
> layer, on a column tile, and whose frame lets a link leave it into the
> layer above. The layer above the frontier is empty apart from the columns
> growing into it.

**Claim.** If (I) holds, any job can meet each goal that is ready, using at
most K new layers (K = 3 today; see 3.3), and (I) still holds afterwards.

The claim rests on three facts that each need a proof and a test:

1. **Connectivity.** In an empty layer, the lane tiles connect every column
   tile, port and S source. `set_lane_ok` already keeps this when a column
   sits on a lane; it must hold for every board the family makes. One job
   grows one spider's tree, so it competes only with the other columns,
   which are fixed points in that layer.
2. **Frames.** Two column tops can be joined whatever their frames, within K
   layers. Today's code says one layer cannot change a frame and two or three
   can; that becomes a lemma with an exhaustive test over frame pairs and
   Hadamard flags.
3. **Capacity.** A column tile is free whenever a spider needs one. This is
   cause C, handled in 3.4.

### 3.2 Exact frames during the search (cause A)

Keep the parity union-find that `block_types` builds at the end, but update
it as each path is committed. When the search checks whether it may meet a
goal (`meets`, `meet_new`, `add_leg`), it asks the union-find for the
partner's true frame instead of the local pin.

This only adds checks at goal meetings, not on every search step, so it is
cheap. The search then only returns paths that pass the block rules, and
`Blocks` becomes a debug assertion.

The turns-only case (done): never trim a spider's last cell that is not a
two-legged turn, and a spider made only of turns keeps its column until
the column grows a straight cell (`Owed::STRAIGHT`), so every spider keeps
a Z block and `block_types` only asserts it.

### 3.3 The fallback that cannot fail (cause B)

This is mostly built: new layers above the frontier cost more than any route
through built cells. To make it a guarantee:

- **Always offer K new layers.** Offer them in the search itself, not by
  raising after a failure. Raise the top only if the chosen path actually
  uses a new cell.
- **Make the high price exact.** It stays (cells in the window × highest
  built price) + 1, so a route through new cells is chosen only when the
  built volume truly has no way through.
- **A deferred goal costs nothing.** It is not a failure: the spider keeps
  its column (I), and a later link job finishes it, as `settle` does now.

### 3.4 Never more open spiders than column tiles (cause C)

How many spiders are open at once is fixed by the order and the diagram, not
by routing. It is close to the widest cut along the order: the `cut_max`
feature in `board_model/features.py`, applied to the actual order, plus
spiders that R13 keeps open.

Two parts:

- **Before packing:** compute the most spiders the order holds open at once,
  and reject a board with fewer column tiles. The board search and the board
  picker then never pick a board that would jam, and the same number is a
  hard lower bound on board size.
- **While packing:** a spider may open a column only if at least one column
  tile stays free for the job that closes the next spider. The current
  "tight" rule in `run` (links first when half the slots hold columns)
  becomes this exact rule.

On lane columns (the gray-cell question): today a column may use a lane when
no slot is free. Allowing it makes the proof of fact 1 harder. Restricting
columns to slots makes it simpler, at the cost of larger boards. Measure the
volume both ways before deciding.

### 3.5 Pricing the column (item 4)

When the job will close the spider, the column cells above its highest
attach point (and above its R13 floor) are cut off at close. So:

- **Starting from the spider's own column**, a path starting at column cell c
  costs the column cells between what must already be kept and c. In Dijkstra
  this is the start state's initial cost.
- **Ending at a neighbour's column**, if this wire is that neighbour's last,
  the same applies on its side. Add a goal-side cost by pushing a virtual
  "goal reached" state with that cost, and return when it is popped.
- **If the spider stays open** (it still owes something), its column runs to
  the frontier anyway, so the column term is zero.

Both are exact adjustments to the weighted search's cost, with no new search
needed.

### 3.6 Waits (cause D)

- **T ports** have a known next-full time. A T goal before that time is
  deferred, not failed. The column keeps the spider reachable, so the wait
  costs layers but never jams.
- **S and fix states** need a free lane cell beside the tree. Every slot on
  a family board should touch a lane; check this per board (a new rule
  alongside B1–B3) so an S state can always be made beside the column top.

## 4. Options that make the proof easier

From the earlier discussion, each one trades volume for a simpler proof:

| Option | Makes easier | Costs | Recommendation |
|---|---|---|---|
| Columns only on slots, never lanes | fact 1 and 3.4 | bigger boards in tight cases | try first, measure |
| Every column top ends in one fixed frame | fact 2: joins in a new layer never conflict | sometimes an extra turn lower down | try if the frame lemma is messy |
| One empty layer per unmet goal | the proof becomes "an empty layer connects two points" | more layers in the worst case only (it is a last resort) | keep as the stated worst case |
| Reserve S, fix and T-route cells ahead of time | cause D | idle cells | only if waits turn out to jam in practice |

## 5. Steps

Each step is measured with `weave bench` (fixtures and scale) for volume and
time, and keeps both independent checkers passing.

1. **Count today's undos and failures** by cause (A, B, C and stuck) across
   fixtures, scale and random boards. This says which causes matter and gives
   a baseline. Small.
2. **Exact frames in the search** (3.2). `Blocks` undo becomes a debug
   assertion. Medium.
3. **Column pricing** (3.5) in the weighted search. Small to medium.
4. **K new layers inside the search** (3.3), with an exhaustive test of the
   frame lemma (fact 2). Medium.
5. **Capacity rule** (3.4): the per-order check before packing, the exact
   admission rule, and a decision on lane columns. Medium.
6. **Remove undo from the normal path.** Keep the block-rule check under
   `debug_assertions`. Add a stress test over random diagrams, orders and
   boards (some deliberately cramped) asserting that every pack either
   finishes or is rejected before it starts. Small once 2–5 hold.

## 6. Feasibility and risks

- **Causes A and B: feasible.** Exact frames and an always-available fallback
  remove the post-hoc failures; the main risk is the frame lemma (fact 2),
  which an exhaustive test settles.
- **Cause C is the real limit.** No routing rule can fit more open spiders
  than the board has column tiles, so this part of the guarantee has to come
  from rejecting boards (or orders) before packing. That fits the board
  picker work: the open-spider count is a hard lower bound for it.
- **Volume.** Proof-friendly rules (slots only, fixed frames) may cost
  volume. Each is measured on its own, and kept only if the cost is small.
- **Speed.** The weighted search is already 2.5–3× slower than breadth-first.
  Offering new layers in every search makes the state space larger. A bucket
  queue (Dial's algorithm) with integer
  costs would win back some of that.
- **Order effects.** With no undo, a bad order no longer fails, but it can be
  large. The portfolio stays useful, and a learned ordering policy becomes the
  natural next lever.
