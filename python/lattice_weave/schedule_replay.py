"""Replay checker for schedules: runs a schedule on a state vector and
compares it with the source circuit.

It reads only the schedule text and an OpenQASM 2 circuit; it shares no
code with the compiler or the schedule writer. Each instruction has its
textbook meaning on logical patches:

- ``Input q p``: patch p starts maximally entangled with a reference qubit
  for circuit qubit q (so the replay yields the whole map, not one state);
- ``Init p 0|+``, ``RequestMagicState p _`` (|0> + e^{iπ/4}|1>),
  ``RequestYState p _`` (|0> + i|1>): a new patch;
- ``MultiBodyMeasure p:P,q:Q,...``: measure the Pauli product, outcome +1;
- ``MeasureSinglePatch p P``: measure P on p, outcome +1, and drop p;
- ``HGate``, ``SGate``, ``LogicalPauli p X|Z``: the gate on p;
- ``Output q p``: patch p is circuit qubit q at the end.

- ``-> m7`` after a measurement names its outcome; ``If m7^m9&m12 G``: gate
  G if both the parity of m7 and m9 and m12 are -1.

Every measurement is taken with outcome +1 (post-selected), or, with
``--random SEED``, with the outcomes a real run would draw, the ``If`` lines
obeyed. The result must equal the circuit's unitary up to a global scalar.
"""

from __future__ import annotations

import argparse
import ast
import json
import operator
import random
import re
import sys

import numpy as np

R2 = np.sqrt(0.5)
H = np.array([[1, 1], [1, -1]]) * R2
S = np.diag([1, 1j])
T = np.diag([1, np.exp(1j * np.pi / 4)])
X = np.array([[0, 1], [1, 0]])
Z = np.diag([1, -1])
# Takes the eigenbasis of each Pauli to the Z basis.
TO_Z = {"Z": np.eye(2), "X": H, "Y": H @ np.diag([1, -1j])}


class _State:
    def __init__(self, max_patches: int):
        self.psi = np.ones((), complex)
        self.names: list[str] = []
        self.max = max_patches
        self.peak = 0

    def add(self, name: str, v) -> None:
        if name in self.names:
            raise ValueError(f"patch {name} already exists")
        if len(self.names) >= self.max:
            raise MemoryError(f"more than {self.max} patches at once")
        self.psi = np.multiply.outer(self.psi, np.asarray(v, complex))
        self.names.append(name)
        self.peak = max(self.peak, len(self.names))

    def axis(self, name: str) -> int:
        if name not in self.names:
            raise ValueError(f"patch {name} does not exist")
        return self.names.index(name)

    def gate(self, name: str, u) -> None:
        i = self.axis(name)
        self.psi = np.moveaxis(np.tensordot(u, self.psi, axes=([1], [i])), 0, i)

    def project(self, terms: list[tuple[str, str]], rng: random.Random | None = None) -> int:
        """Onto the +1 eigenspace of a Pauli product, or with ``rng`` the
        -1 one as often as it occurs; whether it was that."""
        if len({n for n, _ in terms}) != len(terms):
            raise ValueError("a patch appears twice in one measurement")
        for n, p in terms:
            self.gate(n, TO_Z[p])
        parity = np.zeros(self.psi.shape, int)
        for n, _ in terms:
            shape = [1] * self.psi.ndim
            shape[self.axis(n)] = 2
            parity = parity + np.arange(2).reshape(shape)
        minus = 0
        if rng:
            odd = np.where(parity % 2 == 1, self.psi, 0)
            minus = int(rng.random() * np.linalg.norm(self.psi) ** 2 < np.linalg.norm(odd) ** 2)
        self.psi = np.where(parity % 2 == minus, self.psi, 0)
        for n, p in terms:
            self.gate(n, TO_Z[p].conj().T)
        self._norm()
        return minus

    def measure(self, name: str, p: str, rng: random.Random | None = None) -> int:
        minus = self.project([(name, p)], rng) if rng else 0
        self.gate(name, TO_Z[p])
        i = self.axis(name)
        self.psi = np.take(self.psi, minus, axis=i)
        self.names.pop(i)
        self._norm()
        return minus

    def _norm(self) -> None:
        n = np.linalg.norm(self.psi)
        if n < 1e-12:
            raise ValueError("the +1 outcomes have zero probability: the schedule cannot be right")
        self.psi /= n


def peak_patches(lines: list[str]) -> int:
    """The most patches alive at once (reference qubits included), counted
    without running the schedule."""
    live = peak = 0
    for raw in lines:
        w = raw.split("#")[0].split()
        if not w:
            continue
        live += {"Input": 2, "Init": 1, "RequestMagicState": 1, "RequestYState": 1, "MeasureSinglePatch": -1}.get(w[0], 0)
        peak = max(peak, live)
    return peak


def replay(lines: list[str], max_patches: int = 22, rng: random.Random | None = None) -> tuple[np.ndarray, int]:
    """The map a schedule applies (rows: outputs, columns: inputs, qubit 0
    most significant), up to a scalar, and the most patches alive at once.
    ``rng`` draws the measurement outcomes (default: all +1)."""
    if peak_patches(lines) > max_patches:
        raise MemoryError(f"{peak_patches(lines)} patches at once, more than {max_patches}")
    st = _State(max_patches)
    outs: dict[int, str] = {}
    ins: set[int] = set()
    minus: dict[str, int] = {}
    for raw in lines:
        ln = raw.split("#")[0].strip()
        if not ln or ln.startswith("Step"):
            continue
        w = ln.split()
        if w[0] == "If":
            if not all(sum(minus[m] for m in part.split("^")) % 2 for part in w[1].split("&")):
                continue
            w = w[2:]
        op = w[0]
        if op == "Input":
            q, p = int(w[1]), w[2]
            ins.add(q)
            st.add(f"ref{q}", [R2, R2])
            st.add(p, [R2, R2])
            st.project([(f"ref{q}", "Z"), (p, "Z")])
        elif op == "Output":
            outs[int(w[1])] = w[2]
        elif op == "Init":
            st.add(w[1], {"0": [1, 0], "+": [R2, R2]}[w[2]])
        elif op == "RequestMagicState":
            st.add(w[1], [R2, R2 * np.exp(1j * np.pi / 4)])
        elif op == "RequestYState":
            st.add(w[1], [R2, R2 * 1j])
        elif op == "MultiBodyMeasure":
            minus[w[-1]] = st.project([tuple(x.split(":")) for x in w[1].split(",")], rng)
        elif op == "MeasureSinglePatch":
            minus[w[-1]] = st.measure(w[1], w[2], rng)
        elif op == "HGate":
            st.gate(w[1], H)
        elif op == "SGate":
            st.gate(w[1], S)
        elif op == "LogicalPauli":
            st.gate(w[1], {"X": X, "Z": Z}[w[2]])
        else:
            raise ValueError(f"unknown instruction: {ln}")
    n = len(outs)
    if sorted(outs) != list(range(n)) or ins != set(range(n)):
        raise ValueError("inputs and outputs do not cover the same qubits 0..n-1")
    order = [outs[q] for q in range(n)] + [f"ref{q}" for q in range(n)]
    if sorted(order) != sorted(st.names):
        extra = sorted(set(st.names) - set(order))
        raise ValueError(f"patches left over at the end: {extra[:8]}")
    psi = np.transpose(st.psi, [st.axis(a) for a in order])
    return psi.reshape(2**n, 2**n), st.peak


def _angle(text: str) -> float:
    """An angle such as ``-3*pi/4`` or ``0.25*pi``."""
    def value(e: ast.AST) -> float:
        if isinstance(e, ast.Constant) and type(e.value) in (int, float):
            return e.value
        if isinstance(e, ast.Name) and e.id == "pi":
            return np.pi
        if isinstance(e, ast.UnaryOp) and type(e.op) in (ast.USub, ast.UAdd):
            return -value(e.operand) if isinstance(e.op, ast.USub) else value(e.operand)
        if isinstance(e, ast.BinOp) and type(e.op) in _SUMS:
            return _SUMS[type(e.op)](value(e.left), value(e.right))
        raise ValueError
    try:
        return float(value(ast.parse(text.strip(), mode="eval").body))
    except (SyntaxError, ValueError, ZeroDivisionError):
        raise ValueError(f"cannot read the angle {text!r}") from None


_SUMS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _phase(a: float) -> np.ndarray:
    return np.diag([1, np.exp(1j * a)])


def _controlled(u: np.ndarray) -> np.ndarray:
    """``u`` on the last qubits if the first is 1."""
    n = len(u)
    out = np.eye(2 * n, dtype=complex)
    out[n:, n:] = u
    return out


# Up to a global phase, as the comparison is.
SX = H @ S @ H
GATES = {"id": np.eye(2), "h": H, "s": S, "sdg": S.conj().T, "t": T, "tdg": T.conj().T, "x": X, "y": 1j * X @ Z,
         "z": Z, "sx": SX, "sxdg": SX.conj().T, "cx": _controlled(X), "cz": _controlled(Z),
         "swap": np.eye(4)[[0, 2, 1, 3]], "ccx": _controlled(_controlled(X)), "ccz": _controlled(_controlled(Z))}
TURNS = {"rz": _phase, "p": _phase, "u1": _phase, "rx": lambda a: H @ _phase(a) @ H,
         "ry": lambda a: S @ H @ _phase(a) @ H @ S.conj().T}


def qasm_unitary(src: str) -> np.ndarray:
    """The unitary of an OpenQASM 2 circuit of the gates in ``GATES`` and
    ``TURNS``, up to a global phase. Anything else is a ValueError: no
    statement is skipped but the header, ``creg`` and ``barrier``."""
    regs: dict[str, range] = {}
    n = 0
    todo: list[tuple[np.ndarray, list[int]]] = []
    *statements, rest = re.sub(r"//[^\n]*", "", src).split(";")
    if rest.strip():
        raise ValueError(f"cannot read {rest.strip()[:60]!r} (no ';')")
    for text in (x.strip() for x in statements):
        if not text or re.match(r"(OPENQASM|include|creg|barrier)\b", text):
            continue
        if m := re.fullmatch(r"qreg\s+(\w+)\s*\[\s*(\d+)\s*\]", text):
            regs[m[1]] = range(n, n + int(m[2]))
            n += int(m[2])
            continue
        m = re.fullmatch(r"(\w+)\s*(?:\((.*)\))?\s*([\w\s,\[\]]*)", text, re.S)
        if not m or m[1] not in (GATES if m[2] is None else TURNS):
            raise ValueError(f"unsupported statement {text[:60]!r}")
        g = GATES[m[1]] if m[2] is None else TURNS[m[1]](_angle(m[2]))
        args = []
        for arg in m[3].split(","):
            q = re.fullmatch(r"(\w+)\s*(?:\[\s*(\d+)\s*\])?", arg.strip())
            if not q or q[1] not in regs or q[2] and int(q[2]) >= len(regs[q[1]]):
                raise ValueError(f"no such qubit in {text[:60]!r}")
            args.append([regs[q[1]][int(q[2])]] if q[2] else list(regs[q[1]]))
        # A one-qubit gate on a whole register is on each of its qubits.
        for qs in [[q] for q in args[0]] if len(args) == 1 else [[q for a in args for q in a]]:
            if len(g) != 2 ** len(qs) or len(set(qs)) != len(qs):
                raise ValueError(f"wrong qubits in {text[:60]!r}")
            todo.append((g, qs))
    if not n:
        raise ValueError("no qreg in the circuit")
    u = np.eye(2**n, dtype=complex).reshape([2] * 2 * n)
    for g, qs in todo:
        k = len(qs)
        u = np.tensordot(g.reshape([2] * 2 * k), u, axes=(list(range(k, 2 * k)), qs))
        u = np.moveaxis(u, list(range(k)), qs)
    return u.reshape(2**n, 2**n)


def read_schedule(path: str) -> tuple[list[str], str | None]:
    """The instruction lines of a schedule file and the circuit it carries
    (a ``lattice-schedule`` JSON file carries both; a text file only lines).
    Only these two fields are read."""
    with open(path) as fh:
        text = fh.read()
    if text.lstrip().startswith("{"):
        j = json.loads(text)
        if j.get("format") != "lattice-schedule":
            raise SystemExit(f"{path}: not a lattice-schedule file")
        return list(j["instructions"]), ((j.get("diagram") or {}).get("source") or {}).get("qasm")
    return text.splitlines(), None


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    """|<a, b>| / (|a| |b|): 1 exactly when a and b agree up to a scalar."""
    return float(abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b)))


def check(schedule: dict, max_patches: int = 22) -> tuple[str, str]:
    """Replay a schedule's instructions against the circuit it carries:
    (status, message), status one of equal, differs, too large, no circuit,
    unreadable (a circuit with gates the replay does not know)."""
    qasm = ((schedule.get("diagram") or {}).get("source") or {}).get("qasm")
    if qasm is None:
        return "no circuit", "no circuit to compare with"
    try:
        m, peak = replay(list(schedule["instructions"]), max_patches)
    except MemoryError as e:
        return "too large", f"too large to replay ({e})"
    except ValueError as e:
        return "differs", f"FAILS ({e})"
    try:
        u = qasm_unitary(qasm)  # after the replay: its size bounds the circuit's
    except ValueError as e:
        return "unreadable", f"not compared: {e}"
    ov = overlap(u, m)
    ok = ov > 1 - 1e-9
    return ("equal" if ok else "differs"), (f"{'equals the circuit' if ok else 'DIFFERS from the circuit'} "
                                            f"(overlap {ov:.9f}, at most {peak} patches at once)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="weave-replay", description=__doc__.split("\n\n")[0])
    ap.add_argument("schedule", help="a lattice-schedule JSON file, or an instruction list as text")
    ap.add_argument("qasm", nargs="?", help="the source circuit (default: the one a lattice-schedule file carries)")
    ap.add_argument("--max-patches", type=int, default=22,
                    help="give up above this many live patches (memory grows as 2^n)")
    ap.add_argument("--random", type=int, metavar="SEED", help="draw the measurement outcomes (default: all +1)")
    a = ap.parse_args(argv)
    lines, qasm = read_schedule(a.schedule)
    if a.qasm:
        with open(a.qasm) as fh:
            qasm = fh.read()
    if qasm is None:
        print(f"{a.schedule}: no circuit to compare with (give the QASM file)")
        return 2
    try:
        m, peak = replay(lines, a.max_patches, None if a.random is None else random.Random(a.random))
    except MemoryError as e:
        print(f"{a.schedule}: too large to replay ({e})")
        return 2
    except ValueError as e:
        print(f"{a.schedule}: FAILS ({e})")
        return 1
    try:
        u = qasm_unitary(qasm)  # after the replay: its size bounds the circuit's
    except ValueError as e:
        print(f"{a.schedule}: not compared: {e}")
        return 2
    ov = overlap(u, m)
    ok = ov > 1 - 1e-9
    print(f"{a.schedule}: {'equals the circuit' if ok else 'DIFFERS from the circuit'} "
          f"(overlap {ov:.9f}, at most {peak} patches at once)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
