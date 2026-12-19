# How the router finds paths, and what down-weighting older paths would do

## What it does now (`crates/lattice-weave/src/place.rs`)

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
   far: the usual shortest-path heuristic for Steiner trees. S states and
   fixes come last, so the lane cell a state takes cannot block the tree's
   way to its other goals.
5. **Search.** `search()` is a plain BFS over states (cell, incoming axis,
   lattice frame), nine states per cell, so that a pipe's colour and Hadamard
   rules hold. Before it runs, a cheap cell-only BFS (`reachable`) rules out
   goals that cannot be reached at all.
6. **Raising the top.** If a job fails, the top rises, first by 1 layer, then
   by 2 or 3, and it routes again.

Every step costs the same. A path back in the past is as cheap as one at the
top, and BFS takes the fewest cells. The volume is `top × area`, so the only
volume cost the router sees is the top rising when it fails.

## Effect of making older paths cheaper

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
