"""Measurement results of -1: every one is corrected on the spot, a run with
random results is still the circuit, and the outcome checker and
``weave-verify`` notice corrections that are missing, wrong or too early."""

import json
import random

from lattice_weave.corrections import add_corrections
from lattice_weave.outcome_check import check_outcomes
from lattice_weave.schedule import schedule_file, write_schedule
from lattice_weave.schedule_replay import overlap, peak_patches, qasm_unitary, replay
from lattice_weave.verify import corrections, main, reduces_to_wires
from lattice_weave.volume_check import check_volume


def qasm(f):
    return f["diagram"]["source"]["qasm"]


# exp(i pi/8 Z) by injection: the T may turn into its inverse, the S fix undoes it.
T_GATE = ["Step 1", "# block 0,0,1 of spider 0", "Input 0 1", "RequestMagicState 2 2", "MultiBodyMeasure 1:Z,2:Z",
          "MeasureSinglePatch 2 X", "Step 2", "# block 0,0,2 of spider 0", "Init 3 +  # fix slot of spider 0",
          "MultiBodyMeasure 1:Z,3:Z", "MeasureSinglePatch 3 X", "Output 0 1"]
T_QASM = "OPENQASM 2.0;\nqreg q[1];\nt q[0];"


def test_t_gate_by_hand():
    lines = add_corrections(T_GATE)
    assert check_outcomes(lines) == []
    assert "If m1 SGate 3" in lines
    for seed in range(20):
        m, _ = replay(lines, rng=random.Random(seed))
        assert overlap(qasm_unitary(T_QASM), m) > 1 - 1e-9, seed
    assert reduces_to_wires(lines, T_QASM)[0] == "equal"
    assert reduces_to_wires(lines, T_QASM.replace("t q", "tdg q"))[0] == "differs"


def test_fix_in_the_step_of_its_result_is_too_early():
    same = [ln for ln in T_GATE if ln != "Step 2"]
    assert any("before m1 is known" in x["message"] or "not decided by m1" in x["message"] or "not undone" in x["message"]
               for x in check_outcomes(add_corrections(same)))


def test_every_result_is_corrected(volumes):
    for name, f in volumes.items():
        lines = write_schedule(f)
        assert check_outcomes(lines) == [], name
        assert reduces_to_wires(lines, qasm(f))[0] == "equal", name


def test_random_results_are_still_the_circuit(volumes):
    done = 0
    for name, f in volumes.items():
        if f["diagram"]["stats"]["inputs"] > 3:
            continue
        lines, u = write_schedule(f), qasm_unitary(qasm(f))
        for seed in range(3):
            m, _ = replay(lines, rng=random.Random(seed))
            assert overlap(u, m) > 1 - 1e-9, (name, seed)
        done += 1
        # Without the corrections it is not.
        bare = [ln for ln in lines if not ln.startswith("If")]
        assert any(overlap(u, replay(bare, rng=random.Random(s))[0]) < 0.99 for s in range(3)), name
    assert done >= 8


def test_broken_corrections_are_caught(volumes):
    f = volumes["fusion-q3-s1"]
    lines = write_schedule(f)
    ifs = [i for i, ln in enumerate(lines) if ln.startswith("If")]
    for i in random.Random(1).sample(ifs, 60) + [i for i in ifs if "SGate" in lines[i]]:
        assert check_outcomes(lines[:i] + lines[i + 1:]), lines[i]
        flip = lines[i][:-1] + ("Z" if lines[i].endswith("X") else "X") if "Pauli" in lines[i] else None
        if flip:
            assert check_outcomes([*lines[:i], flip, *lines[i + 1:]]), lines[i]


def test_a_fix_that_several_results_decide():
    """The T state goes through one more patch, and that patch's result is
    corrected on the T state: it turns the T around too, and the fix takes both.
    (The packer's own schedules correct it on the spot.)"""
    hop = [*T_GATE[:4], "Init 4 +", "MultiBodyMeasure 2:Z,4:Z", "MeasureSinglePatch 2 X", "MultiBodyMeasure 1:Z,4:Z",
           "MeasureSinglePatch 4 X", *T_GATE[6:]]
    lines = add_corrections(hop)
    lines[lines.index("If m1 LogicalPauli 4 X")] = "If m1 LogicalPauli 2 X"
    assert check_outcomes(lines)
    fix, back = lines.index("If m3 SGate 3"), lines.index("If m5&m3 LogicalPauli 3 Z")
    lines[fix], lines[back] = "If m1^m3 SGate 3", "If m5&m1^m3 LogicalPauli 3 Z"
    assert check_outcomes(lines) == []
    for seed in range(20):
        assert overlap(qasm_unitary(T_QASM), replay(lines, rng=random.Random(seed))[0]) > 1 - 1e-9, seed
    # Leaving out a result, or listening to one more, is wrong.
    for cond in ("m1", "m3", "m1^m2^m3"):
        assert check_outcomes([*lines[:fix], f"If {cond} SGate 3", *lines[fix + 1:]]), cond


def test_reduction_notices_a_wrong_schedule(volumes):
    f = volumes["clifford-q3-s1"]
    lines = write_schedule(f)
    i = next(i for i, ln in enumerate(lines) if ln.startswith("HGate"))
    assert reduces_to_wires(lines[:i] + lines[i + 1:], qasm(f))[0] != "equal"
    i = next(i for i, ln in enumerate(lines) if ln.startswith("RequestMagicState"))
    assert reduces_to_wires([*lines[:i], f"Init {lines[i].split()[1]} +", *lines[i + 1:]], qasm(f))[0] != "equal"


def test_schedule_without_results_is_refused():
    assert "older" in check_outcomes(T_GATE)[0]["message"]


def test_which_corrections_are_simple(volumes):
    lines = write_schedule(volumes["fusion-q3-s1"])
    rows = [r for r in corrections(lines) if "result" in r]
    assert len(rows) == sum(" -> m" in ln for ln in lines)
    hard = [r for r in rows if not r["simple"]]
    assert 0 < len(hard) < len(rows) / 5
    for r in rows:
        assert r["simple"] == all(x == r["spider"] for x in [p["spider"] for p in r["paulis"]] + r["turns"])


def test_verify_command(volumes, tmp_path, capsys):
    sch = schedule_file(volumes["fusion-q2-s0"])
    p = tmp_path / "s.json"
    p.write_text(json.dumps(sch))
    assert main([str(p), "--explain", "--time-limit", "0"]) == 0
    out = capsys.readouterr().out
    assert "VERIFIED" in out and "are undone on their own spider" in out
    i = next(i for i, ln in enumerate(sch["instructions"]) if ln.startswith("If"))
    del sch["instructions"][i]
    p.write_text(json.dumps(sch))
    assert main([str(p), "--time-limit", "0"]) == 1


def test_t_states_are_fixed_off_the_board(random_boards):
    ran = 0
    for name, f in random_boards.items():
        lines = write_schedule(f)
        assert f["volume"] == f["board"]["width"] * f["board"]["height"] * f["steps"]
        assert {e["kind"] for e in f["injections"]} <= {"T", "S"}, name  # no fix on the board
        assert check_volume(f) == [] and check_outcomes(lines) == [], name
        assert reduces_to_wires(lines, qasm(f))[0] == "equal", name
        if len(f["diagram"]["inputs"]) <= 3 and peak_patches(lines) <= 18:
            ran += 1
            for seed in range(3):
                assert overlap(qasm_unitary(qasm(f)), replay(lines, rng=random.Random(seed))[0]) > 1 - 1e-9, (name, seed)
        fixes = [i for i, ln in enumerate(lines) if ln.startswith("If") and "SGate" in ln]
        i = random.Random(name).choice(fixes)
        assert check_outcomes(lines[:i] + lines[i + 1:]), f"{name}: a missing S fix goes unseen"
        late = {**f, "injections": [{**e, "done": f["steps"] + 1} if e["kind"] == "T" else e for e in f["injections"]]}
        assert check_volume(late)
        # Without that mark a result decides an S fix in a later step, not in its own.
        assert check_outcomes([ln.replace("off the board", "") for ln in lines]), name
    assert ran
