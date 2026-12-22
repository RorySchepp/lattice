"""The board network: picks the one board to pack, given the spider order.

``weave-board-net run`` makes the data, trains and tests; see
``docs/board-net.md``.

* ``features``  what the network reads: the circuit, the order, the boards
* ``scorer``    the trained network with numpy alone (what the compile uses)
* ``net``       the same network in PyTorch, for training
* ``circuits``  the training and test circuits
* ``data``      packs circuits on boards with the one-pass packer
* ``train``     fits the network to those packs
* ``evaluate``  one pack each, against today's picker, on unseen circuits
* ``run``       the command: all of it, resumable

A network only chooses among safe boards, so a bad choice costs volume,
never a failed or wrong pack. PyTorch is needed for training only."""
