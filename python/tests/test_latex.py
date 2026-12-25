"""The PDFs of the GUI's LaTeX figures, and the package that draws boards."""

import pytest

from lattice_weave import latex
from lattice_weave.pages import board_package, page

needs_latex = pytest.mark.skipif(not latex.find(), reason="no LaTeX here")


def document(body, preamble="\\usepackage{latticeboard}"):
    return f"\\documentclass[border=4pt]{{standalone}}\n{preamble}\n\\begin{{document}}\n{body}\n\\end{{document}}\n"


def board(body, options=""):
    return document(f"\\begin{{latticeboard}}{options}{{5}}{{3}}\n{body}\n\\end{{latticeboard}}")


def test_reason_is_the_first_error_and_its_line():
    log = "This is pdfTeX\n! Undefined control sequence.\n<recently read> \\no\nl.7 \\no\n       thing\n! Later.\n"
    assert latex.reason(log) == "Undefined control sequence. (line 7)"
    assert "without saying why" in latex.reason("nothing")


def test_without_latex(monkeypatch):
    monkeypatch.setattr(latex, "find", lambda name="pdflatex": None)
    with pytest.raises(ValueError, match="not found"):
        latex.Figures().make(document("ok"))


def test_files_and_how_many_are_kept(monkeypatch):
    monkeypatch.setattr(latex, "find", lambda name="pdflatex": "tex")
    monkeypatch.setattr(latex, "_run", lambda program, text: (text.encode(), ""))
    monkeypatch.setattr(latex, "KEPT", 2)
    f = latex.Figures()
    assert [f.make(t)["pdf"] for t in ("a", "b", "c")] == [0, 1, 2]
    assert f.file("2.pdf") == b"c"
    for bad in ("0.pdf", "9.pdf", "1.tex", "1", "../1.pdf", ""):
        with pytest.raises(ValueError, match="no such figure"):
            f.file(bad)
    for bad in (None, 3, "", "  "):
        with pytest.raises(ValueError, match="no LaTeX given"):
            f.make(bad)


def test_the_viewer_has_the_package():
    text = page("viz.html")
    assert "\\ProvidesPackage{latticeboard}" in text and "</script" not in board_package()


@needs_latex
def test_figure():
    f = latex.Figures()
    assert f.file(f"{f.make(document('ok', ''))['pdf']}.pdf").startswith(b"%PDF")


@needs_latex
def test_it_reads_no_files_elsewhere_and_runs_nothing(tmp_path):
    (tmp_path / "secret.tex").write_text("secret")
    f = latex.Figures()
    with pytest.raises(ValueError, match="LaTeX: "):
        f.make(document(f"\\input{{{tmp_path}/secret.tex}}", ""))
    with pytest.raises(ValueError, match="LaTeX: "):
        f.make(document(f"\\newwrite\\w\\immediate\\openout\\w={tmp_path}/new.tex", ""))
    try:
        f.make(document(f"\\immediate\\write18{{touch {tmp_path}/ran}}ok", ""))
    except ValueError:
        pass
    assert [p.name for p in tmp_path.iterdir()] == ["secret.tex"]


@needs_latex
def test_board_with_everything():
    latex.Figures().make(board(r"""
  \patch{7}{ZX}{(0,0) (1,0)}
  \patch{4}{XZ}{(4,2)}
  \qubit[12]{3}{ZX}{(3,0)}
  \qubit{1}{XX}{(1,2)}
  \ystate{XZ}{(0,2)}
  \blocked{(4,0)}
  \ancilla{(1,1)--(3,1)--(3,2), (4,1)--(3,1)}
  \merge{(1,0)--(1,1), (3,2)--(4,2),
    (4,1)--(5,1)}
  \port{(5,0)--(5,2) (2,-1)}
  \draw (0.5,0.5) -- (1.5,0.5);""", "[title={step 2, again}, margin=1, grey, scale=0.8]"))


@needs_latex
@pytest.mark.parametrize("body, why", [
    (r"\patch{1}{ZX}{(0,0)}\patch{2}{ZX}{(0,0)}", "Two things are on tile (0,0)"),
    (r"\patch{1}{ZX}{(5,0)}", "outside the 5 by 3 board"),
    (r"\patch{1}{ZY}{(0,0)}", "edges of a patch"),
    (r"\port{(1,1)}", "not just outside the board"),
    (r"\ancilla{(0,0)--(1,1)}", "not along a row or a column"),
    (r"\ancilla{(0,0);(1,0)}", 'has ";" where'),
])
def test_board_says_what_is_wrong(body, why):
    with pytest.raises(ValueError) as e:
        latex.Figures().make(board(body))
    assert why in str(e.value)
