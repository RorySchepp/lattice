"""Local corrections: every measurement result undone right after it.

``add_corrections`` names each measurement's result (``-> m7``) and writes,
on the lines that follow, the Paulis that undo a result of -1 (``If m7
LogicalPauli 12 X``). The patches are then exactly as after a +1 result, so
nothing is carried forward and no later line depends on ``m7``.

One kind of flip no Pauli undoes at once: one that turns a T state into its
inverse. It decides the spider's S fix instead: the fix slot becomes
``If m7^m9 SGate p``, the S that turns the inverse back into a T. Where the
slot itself is merged with result -1, an S put there leaves a Z behind,
undone on the spot too (``If m12&m7^m9 LogicalPauli c Z``: both must hold).

Why a Pauli exists: a -1 result is a +1 result after a Pauli that commutes
with everything known about the patches so far, the *stabilizers*, but
anticommutes with what is measured. The tableau below keeps those, with T
states and fix slots as open legs, so that all in between is Clifford."""

from __future__ import annotations

import re

Leg = tuple[str, int]
OFF = "off the board"
"""Marks the patches beside a T port that finish a free T state."""


class _Tableau:
    """The stabilizers, signs aside: per patch, which rows hold X and Z. A row
    touches few patches, so ``on`` lists them; ``age`` is the order of ``x``."""

    def __init__(self) -> None:
        self.x: dict[object, int] = {}
        self.z: dict[object, int] = {}
        self.on: dict[int, set[object]] = {}  # row -> the patches it is on
        self.age: dict[object, int] = {}
        self.born = 0
        self.rows = 0  # rows in use
        self.legs = 0  # rows that reach an open leg

    def row(self) -> int:
        b = ~self.rows & (self.rows + 1)
        self.rows |= b
        self.on[b] = set()
        return b

    def add(self, p: object, x: int, z: int) -> None:
        self.x[p], self.z[p] = x, z
        self.born += 1
        self.age[p] = self.born
        for b in _bits(x | z):
            self.on[b].add(p)

    def drop(self, p: object) -> None:
        for b in _bits(self.x.pop(p) | self.z.pop(p)):
            self.on[b].discard(p)
        del self.age[p]

    def patch(self, p: str, plus: bool) -> None:
        b = self.row()
        self.add(p, *((b, 0) if plus else (0, b)))

    def open(self, leg: Leg, p: str) -> None:
        a, b = self.row(), self.row()
        for q in (leg, p):
            self.add(q, a, b)
        self.legs |= a | b

    def flips(self, terms: list[tuple[object, str]]) -> int:
        """The rows a Pauli product anticommutes with."""
        out = 0
        for p, c in terms:
            out ^= self.z[p] if c == "X" else self.x[p] if c == "Z" else self.x[p] ^ self.z[p]
        return out

    def content(self, row: int) -> list[tuple[object, str]]:
        """The Pauli product in the row."""
        return [(p, ("Y" if self.z[p] & row else "X") if self.x[p] & row else "Z")
                for p in sorted(self.on[row], key=self.age.__getitem__)]

    def multiply(self, row: int, into: int, keep: bool = True) -> None:
        """Multiply the row into those of ``into``; without ``keep`` it is
        empty after."""
        change = into if keep else into | row
        for p in list(self.on[row]):
            x, z = self.x[p], self.z[p]
            nx, nz = x ^ change if x & row else x, z ^ change if z & row else z
            self.x[p], self.z[p] = nx, nz
            for b in _bits((x | z) ^ (nx | nz)):
                self.on[b] ^= {p}

    def measure(self, terms: list[tuple[str, str]], row: int) -> None:
        """``row`` anticommutes with the terms and gives way to them."""
        self.multiply(row, self.flips(terms) & ~row, keep=False)
        for p, c in terms:
            if c in "XY":
                self.x[p] |= row
            if c in "ZY":
                self.z[p] |= row
            self.on[row].add(p)
        self.legs &= ~row


def _bits(x: int) -> list[int]:
    out = []
    while x:
        out.append(x & -x)
        x &= x - 1
    return out


def _through_legs(t: _Tableau, hit: int, free: set[Leg]) -> int:
    """No row on patches alone undoes the result: make, by multiplying rows,
    one that beyond them only holds X on legs of ``free``. 0 if there is
    none."""
    rows = _bits(t.legs)
    words = dict.fromkeys(rows, 0)
    k = 0
    for p in [p for p in t.x if isinstance(p, tuple)]:
        for col in (t.z[p],) if p in free else (t.x[p], t.z[p]):
            for r in rows:
                if col & r:
                    words[r] |= 1 << k
            k += 1
    done: list[tuple[int, int, int]] = []  # leading bit, word, rows multiplied
    for r in rows:
        w, m = words[r], r
        for lead, word, made in done:
            if w & lead:
                w, m = w ^ word, m ^ made
        if w:
            done.append((1 << (w.bit_length() - 1), w, m))
        elif (m & hit).bit_count() & 1:
            keep = next(b for b in _bits(m) if b & hit)
            for b in _bits(m & ~keep):
                t.multiply(b, keep)
            return keep
    return 0


def _near(t: _Tableau, rows: list[int], home: dict[str, int], spider: int) -> tuple[int, int]:
    """The row that corrects the fewest patches of spiders other than
    ``spider``, then the fewest patches; and how many of other spiders."""
    size = {r: (sum(home.get(p, spider) != spider for p in t.on[r]), len(t.on[r])) for r in rows}
    best = min(rows, key=lambda r: (size[r], r))
    return best, size[best][0]


def _nearer(t: _Tableau, row: int, hit: int, far: set[str]) -> None:
    """Multiply into ``row`` what brings its Paulis nearer: rows on patches
    alone, which nothing can tell apart from doing nothing."""
    def cost(at: dict[object, str]) -> tuple[int, int]:
        return sum(p in far for p in at), len(at)

    others = _bits(t.rows & ~t.legs & ~hit & ~row)
    now = dict(t.content(row))
    changed = True
    while changed:
        changed = False
        for r in others:
            if t.on[r].isdisjoint(now):
                continue
            new = dict(now)
            for p, c in t.content(r):
                old = new.pop(p, None)
                if old is None:
                    new[p] = c
                elif old != c:
                    new[p] = next(x for x in "XYZ" if x not in (old, c))
            if cost(new) < cost(now):
                t.multiply(r, row)
                now, changed = new, True


def add_corrections(lines: list[str]) -> list[str]:
    """The instruction list with every result named and corrected. A result
    nothing can undo in time gets a comment that says so."""
    fix_step, step = {}, 0
    for ln in lines:
        if ln.startswith("Step"):
            step = int(ln.split()[1])
        elif m := re.search(r"# fix slot of spider (\d+)", ln):
            fix_step[int(m.group(1))] = step
    t = _Tableau()
    out: list[str] = []
    legs: set[Leg] = set()
    signs: dict[int, set[int]] = {}  # T spider -> the results that flip its T
    leg_of: dict[str, Leg] = {}  # the patch a T state or fix slot arrives as
    home: dict[str, int] = {}  # the spider that last worked on each patch
    off: set[int] = set()  # T spiders finished off the board
    n, step, spider = 0, 0, -1
    for ln in lines:
        w = ln.split("#")[0].split()
        if ln.startswith("# block"):
            spider = int(ln.split()[-1])
        if not w or w[0] == "Step":
            step = int(w[1]) if w else step
            out.append(ln)
            continue
        op = w[0]
        if op not in ("MultiBodyMeasure", "MeasureSinglePatch"):
            out.append(ln)
            p = w[1]
            if op not in ("Input", "Output"):
                home[p] = spider
            if op == "Input":
                home[w[2]] = spider
                t.open(("in", int(p)), w[2])
            elif op == "RequestMagicState":
                if OFF in ln:
                    off.add(spider)
                t.open(("T", spider), p)
                leg_of[p] = ("T", spider)
                signs[spider] = set()
                legs.add(("T", spider))
            elif op == "RequestYState":
                t.patch(p, True)
                t.z[p] = t.x[p]
            elif op == "Init" and "# fix slot" in ln:
                t.open(("fix", spider), p)
                leg_of[p] = ("fix", spider)
                legs.add(("fix", spider))
                if signs.get(spider):
                    out.append(f"If {_xor(signs[spider])} SGate {p}")
            elif op == "Init":
                t.patch(p, w[2] == "+")
            elif op == "HGate":
                t.x[p], t.z[p] = t.z[p], t.x[p]
            elif op == "SGate":
                t.z[p] ^= t.x[p]
            continue
        single = op == "MeasureSinglePatch"
        terms = [(w[1], w[2])] if single else [(a, c) for a, c in (x.split(":") for x in w[1].split(","))]
        home |= dict.fromkeys((p for p, _ in terms), spider)
        n += 1
        out.append(f"{ln} -> m{n}")
        hit = t.flips(terms)
        if not hit:
            out.append(f"# m{n} is always +1")
            if single:
                raise ValueError(f"patch {w[1]} is measured out with a result known before")
            continue
        # Legs an X may be left on: T states whose S fix is still to be
        # decided, and fix slots, whose S (or none) is known by now.
        # (Off the board the slot comes in the T's own step, a few lines on.)
        free = {q for q in legs if q[0] == "fix" or step < fix_step.get(q[1], 0)
                or q[1] in off and ("fix", q[1]) not in legs}
        merged = {leg_of[p] for p, _ in terms if p in leg_of} if not single else set()
        plain = _bits(hit & ~t.legs)
        # Best undone on the spider itself or a wire just leaving it, else at
        # the T state or slot being merged, else on other spiders.
        own = [r for r in _bits(hit & t.legs) if merged & free
               and {(q, c) for q, c in t.content(r) if isinstance(q, tuple)} == {(q, "X") for q in merged & free}]
        row, away = _near(t, plain, home, spider) if plain else (0, 1)
        if own and (away or spider in off and merged):
            row = _near(t, own, home, spider)[0]
        elif away:
            row = row or _through_legs(t, hit, free)
            if row:
                _nearer(t, row, hit, {p for p, v in home.items() if v != spider})
        fixes = t.content(row) if row else []
        row = row or _bits(hit)[-1]
        t.measure(terms, row)
        if not fixes:
            out.append(f"# m{n} comes too late to be corrected")
        gone = w[1] if single else None
        for q, c in fixes:
            if isinstance(q, str):
                out += [f"If m{n} LogicalPauli {q} {x}" for x in ("XZ" if c == "Y" else c) if q != gone]
            elif q[0] == "T":
                signs[q[1]] ^= {n}
                out.append(f"# m{n} turns the T of spider {q[1]} into its inverse: its S fix decides by it")
            elif signs.get(q[1]):
                # An X passing the slot's S leaves a Z: undone where it shows.
                at = next(((p, x) for p in reversed(t.x) if isinstance(p, str) and p != gone for x in "ZXY"
                           if t.flips([(p, x)]) == t.flips([(q, "Z")])), None)
                if at is None:
                    out.append(f"# m{n} comes too late to be corrected")
                else:
                    out += [f"If m{n}&{_xor(signs[q[1]])} LogicalPauli {at[0]} {x}"
                            for x in ("XZ" if at[1] == "Y" else at[1])]
        if single:
            t.rows &= ~row
            t.drop(w[1])
            del home[w[1]]
    return out


def _xor(ms: set[int]) -> str:
    return "^".join(f"m{i}" for i in sorted(ms))
