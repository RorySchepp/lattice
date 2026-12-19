# Two notes: ZX diagrams per step, and how the router finds paths

## 1. A ZX diagram for every step, checked by composing them

### Can each step have its own ZX diagram?

Yes. A schedule is a stack of layers, and each block in a layer is already read
as a ZX spider: `volume_check.py` (`_check_meaning`) turns the whole volume into
one ZX graph, reduces it, and compares it with the input diagram. Cutting that
graph between layer t and layer t+1 gives one diagram per step:

- **Nodes:** the blocks of step t, injections made in step t (T and S states),
  and the input boundaries (step 1) or output boundaries (last step).
- **Edges inside the step:** pipes between blocks in the same layer, plain or
  Hadamard.
- **Open legs:** every pipe that crosses the cut to step t+1 becomes an output
  leg of step t and an input leg of step t+1. A leg is named by its tile, so the
  legs of consecutive steps match by tile.

So step t is a linear map from "the cells alive across the cut below" to "the
cells alive across the cut above". In the viewer, each slide would show this
small diagram next to the board. It is smaller than the board because lanes
with no branch are identities and fuse away.

### Verifying by putting them back together

The check is: compose D1 ; D2 ; ... ; DN, joining step t's output legs to step
t+1's input legs by tile, then reduce. The result must equal the input diagram,
up to a scalar, which is what "the correct normal form" means here. Ways to test
equality:

1. **Graph-like normal form plus pyzx `full_reduce`.** Reduce both sides.
   Compare the reduced graphs, or reduce `composed ; adjoint(input)` and check
   it gives the identity. This works at any size but can say "don't know": a
   reduced graph that is not the identity is not proof of a mistake.
2. **Tensor comparison** (`pyzx.compare_tensors`). Exact and simple, up to
   about 20 open legs. `frontend.py` already uses it for circuits.
3. **Rewrite certificate.** Record the fusions and identity removals the
   checker applies as a short proof, step by step. This is the strongest form,
   and it also explains which step broke a check that fails.

### What it adds over the current check

The current check proves the whole volume right, or reports it wrong with a
spider. Per-step diagrams add locality:

- If the composition fails, compose prefixes D1..Dk and compare them with the
  matching slice of the input. The first k that fails is the step where the
  mistake is. Prefixes are not always comparable, so you need the slice of the
  input that the schedule had finished by step k. That is available, because
  every wire records the step it was realised in (`realisedStep`).
- For ML, each step becomes a labelled (state, action, partial meaning) triple.

### Costs and catches

- **Open legs per cut.** The number of open legs at a cut can be large: every
  live lane crossing it. Fuse lanes that do not branch before showing or
  checking a step. After that, the count is about the number of open spiders,
  as the spacetime view shows.
- **Long-lived spiders.** A spider spans many steps. Its pieces in each step are
  same-colour spiders joined by legs, so the composition fuses them back
  together; the phase belongs to exactly one piece (where its T or S injection
  lands). Each step's diagram is correct on its own, but the phase of a spider
  only appears in the step with the injection.
- **Factories.** A T state arriving in step t is a one-legged Z(π/4) node in
  D_t. Waiting T states are not in the diagram; their timing is checked
  separately, as now.

### Suggested build

1. In `volume_check.py`, split the graph construction by layer. Name the legs
   that cross a cut `(t, tile)`. About 80 lines, reusing what `_check_meaning`
   already builds.
2. `compose(steps)`: join legs, then run the existing reduction. Assert it
   matches the whole-volume result, so both paths check each other.
3. Prefix search for the first bad step: an extra finding that points at a
   step, not only a spider.
4. Viewer: per step, a small diagram of D_t after fusing lanes. The data comes
   from the schedule file, which already has the blocks and pipes. The viewer
   needs about 150 lines plus a check in `tools/check.js`.

This is worth doing. Steps 1 and 2 cost little and double-check the existing
meaning check. Step 4 is the most visible to a user.

## 2. How the router finds paths, and what down-weighting older paths would do

### What it does now (`crates/lattice-weave/src/place.rs`)

The packer handles spiders in the chosen order. For each spider, `grow_in`
builds the spider's tree:

1. **Goals.** These are the cells the spider must touch:
   - its wires that are ready;
   - a T port, for a T spider, no earlier than the port's next full time;
   - an S state (made in a free lane cell beside it);
   - a fix, one step later;
   - if it still owes something, a column to stay alive in.
2. **Window.** It only routes in layers `tmin..top`, where
   `tmin = top - max(3*(W+H), 16)`. Older layers are frozen.
3. **Seed.** All free cells in the window that meet a goal are the start. A
   breadth-first search then finds the nearest other goal.
4. **Grow.** It repeatedly joins the nearest unmet goal to the tree grown so
   far: the usual shortest-path heuristic for Steiner trees.
5. **Search.** `search()` is a plain BFS over states (cell, incoming axis,
   lattice frame), nine states per cell, so that a pipe's colour and Hadamard
   rules hold. Before it runs, a cheap cell-only BFS (`reachable`) rules out
   goals that cannot be reached at all.
6. **Raising the top.** If a job fails, the top rises, first by 1 layer, then
   by 2 or 3, and it routes again.

Every step costs the same. A path back in the past is as cheap as one at the
top, and BFS takes the fewest cells. The volume is `top × area`, so the only
volume cost the router sees is the top rising when it fails.

### Effect of making older paths cheaper

The proposal is to give a cell in layer t a cost that falls as t gets older
(further below the top). Expected effects:

**Good**
- **Holes fill.** Paths would prefer to go back and use empty space in older
  layers instead of the free cells near the top. This leaves the top free for
  later spiders, so the top rises less often and volume should fall. This is
  the main reason to try it. The packing is T-bound now (10-step factories), so
  there is idle space in the past to use.
- **Less blocking at the top.** The frontier stays open longer, so fewer jobs
  fail and fewer re-routes happen.

**Bad**
- **Longer paths.** The route goes down, across and back up, so it uses more
  cells. Volume is fixed by top × area, so this costs nothing directly, but it
  uses space other spiders might need later, and a big tree blocks more.
- **Spiders live longer** in time, so more spiders are open at once. That means
  more crowding in the window, and possibly more failures later. It may also
  make a T port's use land earlier than it could, which does not help, since a
  T port's timing is a lower bound.
- **Window edge.** With older cells cheap, routes pile up near `tmin`. Then the
  window size starts to matter; it may need to shrink or the weight may need to
  be capped there.
- **Speed.** BFS is no longer exact; the search needs Dijkstra or a bucket
  queue. With small integer weights (for example 1 at the top and 0.5 rounded
  to 1/2 units below), a bucket queue (Dial's algorithm) keeps it near BFS
  speed. Expect about a 1.3–2x slower router, offset in part by fewer re-routes.
- **Stronger order effect.** Which spider goes first, and takes the cheap past
  cells, matters more. The best order may change.

**How to test it**
1. Add `past_weight` (0 = current behaviour) to `PlaceOptions`. Use cost
   `1 + w·(t − tmin)/(top − tmin)`, so cells near the top cost more, and run a
   Dial queue in `search`.
2. Run `weave bench` on fixtures and scale at w = 0, 0.25, 0.5, 1. Record
   volume, steps, cells used and time.
3. Keep the weight if the volume falls by more than about 3% on scale without
   failing fixtures. The board search can also try two weights as two orders,
   which costs only time.

My guess: a small gain (2–8% volume) on T-bound circuits, and none or a little
worse on wire-bound ones. It is cheap enough to measure.
