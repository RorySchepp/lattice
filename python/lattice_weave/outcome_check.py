"""The outcome checker: do a schedule's corrections undo every -1 result?

It reads only the instruction list and shares no code with the writer. It
goes through the list with the *stabilizers* of the patches (the Pauli
products that hold +1), and per result ``m`` with the ones a -1 would turn
to -1. The ``If m ...`` lines right after the measurement must turn all of
them back, so that no trace of ``m`` is left when the next operation comes.
Two flips may remain, each at a leg cut open so that all else is Clifford:

- an X at a T state: T becomes its inverse, and ``m`` joins the results the
  spider's S fix must be decided by. The fix (``If m3^m8 SGate p``) must
  list exactly those, all of an earlier step, and its S must reach the T's
  own spider, as S and not its inverse;
  Off the board (``# off the board``: the patches that finish a free T
  state) a result of the same step will do, if only such patches are in it;
- an X at a fix slot: with an S there it leaves a Z, which the lines
  ``If m9&m3^m8 ...`` must undo at once.

Every combination of results is covered: a correction restores the state
itself, so the results cannot add up. That the schedule with all results +1
is the circuit is for ``weave-verify`` or the replay to say."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

Finding = dict[str, Any]
Term = tuple[Any, str]


def _ones(x: int) -> Iterator[int]:
    while x:
        yield x & -x
        x &= x - 1


class _Known:
    """Stabilizers by column: bit r of ``x[p]`` and ``z[p]`` is row r's
    Pauli on patch p (both: Y), bit r of ``minus`` its sign."""

    def __init__(self) -> None:
        self.x: dict[Any, int] = {}
        self.z: dict[Any, int] = {}
        self.minus = 0
        self.used = 0

    def new(self) -> int:
        r = (self.used + 1) & ~self.used
        self.used |= r
        return r

    def anti(self, terms: list[Term]) -> int:
        a = 0
        for p, c in terms:
            a ^= {"X": self.z[p], "Z": self.x[p], "Y": self.x[p] ^ self.z[p]}[c]
        return a

    def spread(self, r: int, rows: int) -> None:
        """Multiply row ``r`` into ``rows``, signs included (factors of i
        are counted modulo 4 per row in two bit planes), and empty it."""
        lo = hi = 0
        for p in [p for p, x in self.x.items() if (x | self.z[p]) & r]:
            x, z = self.x[p], self.z[p]
            a, b = x & r, z & r
            nx, nz = x ^ (rows if a else 0), z ^ (rows if b else 0)
            cross = x & (rows if b else 0)
            clash = ((rows if a else 0) & z) ^ cross
            hi ^= (lo ^ nx ^ nz ^ cross) & clash
            lo ^= clash
            self.x[p], self.z[p] = nx & ~r, nz & ~r
        self.minus ^= hi & rows ^ (rows if self.minus & r else 0)
        self.minus &= ~r

    def measure(self, terms: list[Term]) -> int:
        """The +1 result; the row the product now has, 0 if it was known."""
        hit = self.anti(terms)
        if not hit:
            return 0
        r = hit & -hit
        self.spread(r, hit ^ r)
        for p, c in terms:
            self.x[p] |= r if c != "Z" else 0
            self.z[p] |= r if c != "X" else 0
        return r

    def holds(self, terms: list[Term]) -> bool:
        """Is the product, which commutes with all rows, +1 (not -1)?"""
        want = dict(terms)
        cols = [(self.x[p], want.get(p, "I") in "XY") for p in self.x]
        cols += [(self.z[p], want.get(p, "I") in "ZY") for p in self.z]
        # Which rows multiply to it: solve bit by bit over the columns.
        solved: list[tuple[int, int, bool]] = []
        for col, bit in cols:
            for lead, c, b in solved:
                if col & lead:
                    col, bit = col ^ c, bit ^ b
            if col:
                lead = col & -col
                solved = [(ld, c ^ col, b ^ bit) if c & lead else (ld, c, b) for ld, c, b in solved]
                solved.append((lead, col, bit))
        acc: dict[Any, tuple[bool, bool]] = {}
        turns = 0  # powers of i, each row a product of i^(xz) X^x Z^z
        for r in (ld for ld, _, b in solved if b):
            turns += 2 * bool(self.minus & r)
            for p in self.x:
                a, b = bool(self.x[p] & r), bool(self.z[p] & r)
                if a or b:
                    c, d = acc.get(p, (False, False))
                    turns += (a and b) + 2 * (d and a)
                    acc[p] = (a ^ c, b ^ d)
        turns -= sum(a and b for a, b in acc.values())
        return turns % 4 == 0


def _condition(text: str) -> list[frozenset[str]]:
    """``m9&m3^m8``: both m9 and the parity of m3 and m8."""
    return [frozenset(x.split("^")) for x in text.split("&")]


def check_outcomes(lines: list[str], trace: list[dict] | None = None) -> list[Finding]:
    """The findings, in the volume checker's form. ``trace``, if given,
    gets one entry per result: what undid it, where."""
    out: list[Finding] = []
    step, block = 0, ""

    def bad(msg: str, **at: Any) -> None:
        if len(out) < 200:
            out.append({"rule": "Outcomes", "message": msg, "at": {"step": step, **at}})

    k = _Known()
    when: dict[str, int] = {}
    flips: dict[Any, set[str]] = {}  # T leg -> the results that turn it around
    off: set[str] = set()  # patches off the board, and the results of those alone
    slots: dict[Any, tuple[frozenset[str], int]] = {}  # slot leg -> its decision, step
    if not any(" -> m" in ln for ln in lines):
        bad("the instructions name no results and correct none (an older schedule)")
        return out
    code = [(i, w) for i, ln in enumerate(lines) if (w := ln.split("#")[0].split()) or ln.startswith("# block")]
    i = 0
    while i < len(code):
        at, w = code[i]
        i += 1
        if not w:
            block = lines[at][8:]
            continue
        op, p = w[0], w[1]
        if op in ("Init", "RequestMagicState") and "off the board" in lines[at]:
            off.add(p)
        if op == "Step":
            step = int(p)
        elif op == "Input" or op == "RequestMagicState" or op == "Init" and i < len(code) and (
                code[i][1][:1] == ["If"] and code[i][1][2:] == ["SGate", p]):
            leg = ("in" if op == "Input" else "T" if op == "RequestMagicState" else "fix", int(p))
            p = w[2] if op == "Input" else p
            a, b = k.new(), k.new()
            for q in (leg, p):
                k.x[q], k.z[q] = a, b
            if leg[0] == "T":
                flips[leg] = set()
            elif leg[0] == "fix":
                if w[2] != "+":
                    bad(f"fix slot {p} does not start as |+>")
                cond = _condition(code[i][1][1])
                i += 1
                if len(cond) != 1:
                    bad(f"the S of fix slot {p} is not decided by one parity")
                slots[leg] = (cond[0], step)
        elif op in ("Init", "RequestYState"):
            r = k.new()
            k.x[p], k.z[p] = (r, r) if op == "RequestYState" else (r, 0) if w[2] == "+" else (0, r)
        elif op == "HGate":
            k.minus ^= k.x[p] & k.z[p]
            k.x[p], k.z[p] = k.z[p], k.x[p]
        elif op == "SGate":
            k.minus ^= k.x[p] & k.z[p]
            k.z[p] ^= k.x[p]
        elif op == "LogicalPauli":
            k.minus ^= k.anti([(p, w[2])])
        elif op == "If":
            bad(f"a correction that does not follow its measurement: {lines[at]}")
        elif op in ("MultiBodyMeasure", "MeasureSinglePatch"):
            single = op == "MeasureSinglePatch"
            terms: list[Term] = [(p, w[2])] if single else [tuple(x.split(":")) for x in p.split(",")]  # type: ignore[misc]
            fixes = []
            while i < len(code) and code[i][1][:1] == ["If"]:
                fixes.append(code[i][1])
                i += 1
            if "->" not in w:
                bad(f"a result without a name: {lines[at]}")
                m = f"line {at + 1}"
            else:
                m = w[w.index("->") + 1]
            if m in when:
                bad(f"two results are called {m}")
            when[m] = step
            if all(q in off for q, _ in terms):
                off.add(m)
            row = k.measure(terms)
            if not row:
                if not k.holds(terms):
                    bad(f"{m} can only be -1")
                if single:
                    bad(f"patch {p} is measured out though its result {m} is known before")
                    return out
                continue
            # What a -1 turns around: the product measured or, if its patch
            # goes, whatever is only known together with it.
            left = (k.x[p] | k.z[p]) & ~row if single else row
            after: dict[frozenset[str], int] = {}
            undone: list[str] = []
            for f in fixes:
                cond = _condition(f[1])
                if f[2] != "LogicalPauli" or cond[0] != {m} or len(cond) > 2:
                    bad(f"not a correction of {m}: {' '.join(f)}")
                elif single and f[3] == p or f[3] not in k.x:
                    bad(f"{m} is corrected on patch {f[3]}, which is gone")
                elif len(cond) == 2:
                    after[cond[1]] = after.get(cond[1], 0) ^ k.anti([(f[3], f[4])])
                    undone.append(f"{f[4]} on {f[3]} if its S was used")
                else:
                    left ^= k.anti([(f[3], f[4])])
                    undone.append(f"{f[4]} on {f[3]}")
            # What the Paulis leave must be X flips at legs, no other trace.
            legs = _at_legs(k, left, [*flips, *slots]) if left else []
            if legs is None:
                bad(f"{m} is not undone: a result of -1 changes what follows", block=block)
                legs = []
            for q in legs:
                if q in flips:
                    flips[q] ^= {m}
                    undone.append(f"turns T state {q[1]} around, for its S fix")
                elif slots[q][0]:
                    c = slots[q][0]
                    after[c] = after.get(c, 0) ^ k.anti([(q, "Z")])
            for c, rest in after.items():
                if rest:
                    bad(f"{m} with the S decided by {'^'.join(sorted(c))}: a Z is left", block=block)
                late = [x for x in c if when.get(x, step) >= step and not (m in off and x in off)]
                if late:
                    bad(f"{m}'s correction uses {late[0]}, not known by then")
            if trace is not None:
                trace.append({"result": m, "step": step, "block": block, "measured": p if not single else f"{p}:{w[2]}",
                              "undone": undone})
            if single:
                # The patch's own row goes with it.
                k.used &= ~row
                del k.x[p], k.z[p]
        elif op != "Output":
            bad(f"unknown instruction: {lines[at]}")
    # Every T that can be turned around has a slot with an S that undoes it.
    for t, ms in flips.items():
        if not ms:
            continue
        z = k.anti([(t, "Z")])
        near = [s for s in slots if k.anti([(s, "Z")]) == z]
        same = [s for s in near if slots[s][0] == ms]
        if not same:
            miss = ms ^ slots[near[0]][0] if near else ms
            bad(f"T state {t[1]}: its S fix is not decided by {', '.join(sorted(miss)[:5])}")
        elif not k.holds([(t, "Z"), (same[0], "Z")]):
            bad(f"T state {t[1]}: its S fix acts as the inverse of S")
        else:
            s = same[0]
            late = [m for m in ms if when[m] > slots[s][1] or when[m] == slots[s][1] and not (
                m in off and str(s[1]) in off)]
            if late:
                bad(f"T state {t[1]}: its S fix is decided in step {slots[same[0]][1]}, before {late[0]} is known")
    undone_t = [s for s, (c, _) in slots.items() if not any(
        ms == c and k.anti([(t, "Z")]) == k.anti([(s, "Z")]) for t, ms in flips.items())]
    for s in undone_t:
        bad(f"fix slot {s[1]} applies an S that no T state asks for")
    return out


def _at_legs(k: _Known, left: int, legs: list[Any]) -> list[Any] | None:
    """The legs an X at which leaves exactly ``left``, or None."""
    near = {q: k.z[q] for q in legs}
    for q, a in near.items():
        if a == left:
            return [q]
    basis: list[tuple[int, int, frozenset]] = []
    for q, a in near.items():
        use = frozenset([q])
        for lead, b, u in basis:
            if a & lead:
                a, use = a ^ b, use ^ u
        if a:
            basis.append((a & -a, a, use))
    use = frozenset()
    for lead, b, u in basis:
        if left & lead:
            left, use = left ^ b, use ^ u
    return None if left else list(use)
