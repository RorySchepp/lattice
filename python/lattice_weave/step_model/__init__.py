"""The step-by-step spider policy as a graph network.

``net.StepNet`` reads the whole diagram on its board (the order model's
spider features and its message passing over wires and gflow) and gives
every spider its own weights for the packer's step features
(``core.step_features()``) plus a bias. The packer then scores each
waiting spider before every placement, ``Σ wᵥᵢ·fᵢ + bᵥ``, lowest first
(``{"net_weights": ...}`` orders). The network runs once per diagram; the
packer does the per-step work.

``train`` (``weave-step-train``) learns it from results: pack every training
circuit with the built-in orders and the network's own orders (its best
guess and a few drawn from it), keep each circuit's best pack, record that
pack's choices (``core.trace``) and train the network to make them; repeat.
Needs PyTorch.
"""
