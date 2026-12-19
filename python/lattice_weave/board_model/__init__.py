"""A learned board picker for the board search.

The board search (``crates/lattice-weave/src/search.rs``) finds a board by
packing: it starts from small near-square boards and walks to neighbours
while the volume drops. This package lets a model propose the boards the
walk starts from instead, read off the ZX diagram alone:

* ``features``  numbers from a diagram and from a board (no PyTorch needed)
* ``space``     the boards a picker may propose for a diagram
* ``picker``    the ``BoardPicker`` interface, the built-in picker and the
                model picker; ``search_with`` runs the search from a picker
* ``data``      ``weave-board-data``: the training set, made by the search
* ``model``     the PyTorch scorer (predicts a board's greedy volume)
* ``train``     ``weave-board-train``: fits the scorer on the training set
* ``evaluate``  ``weave-board-eval``: model-started search against the full one

The walk always runs from the proposed boards, so a poor proposal costs
time and volume but never correctness: every result is a normal packing.
PyTorch is only needed for ``model``, ``train``, ``evaluate`` and
``ModelPicker``: ``pip install -e '.[ml]'``.
"""
