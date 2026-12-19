"""A learned placement order for the spider packer.

The packer (``crates/lattice-weave/src/place.rs``) places spiders one at a
time; which one goes next is the order, the biggest single lever on the
volume. ``core.place(..., given=[...])`` takes the order as a priority list
(first tried first), so a policy chooses the list and the packer stays the
same. This package:

* ``features``  per-spider numbers and the diagram's edges (no PyTorch)
* ``data``      ``weave-order-data``: diagrams, their board, and many packs
                (the portfolio and extra shuffled orders) with the order
                each actually placed spiders in and its volume
* ``policy``    the PyTorch policy: a graph network scores every spider;
                sorting by score is the order, and the scores define a
                Plackett-Luce distribution over orders to sample and learn
* ``train``     ``weave-order-train``: imitation of the best orders, then
                REINFORCE with the packed volume as the reward
* ``evaluate``  ``weave-order-eval``: the policy against the portfolio
* ``order``     the ``OrderPolicy`` interface and ``place_with``

The packer checks everything, so an order can only cost volume (or fail to
fit, which ``place`` reports), never give a wrong layout. PyTorch is needed
for ``policy``, ``train``, ``evaluate`` and ``ModelOrder``:
``pip install -e '.[ml]'``.
"""
