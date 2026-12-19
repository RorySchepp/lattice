"""Learned router costs for the spider packer.

The router finds each path with a weighted search when ``core.place`` or
``core.search`` gets ``route_costs``: a weight ``θᵢ`` per cell feature
(``core.route_features()``: height in the window, top layer, slot, port,
beside a port, crowding), a cell of the built volume costing
``max(0.05, 1 + Σ θᵢ·fᵢ)``. All zeros prices every cell alike. The router
still checks every rule, so costs can only change which valid paths are
taken (and so the volume), never give a wrong layout.

The weights are few, and the packer is not differentiable, so they are
tuned by an evolution strategy (CMA-ES) on packed volumes:

* ``costs``     load and save a weight file; ``items`` loads circuits
* ``cmaes``     a small CMA-ES (numpy)
* ``tune``      ``weave-route-tune``: tune the weights on circuits and
                their boards (a ``weave-order-data`` file, or the
                repository's diagrams)
* ``evaluate``  ``weave-route-eval``: tuned costs against breadth-first
                routing and uniform costs, on held-out circuits

Needs no PyTorch.
"""
