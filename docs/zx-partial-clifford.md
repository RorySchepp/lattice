# The ZX diagram

A circuit has many equal ZX diagrams, and some pack much smaller. The
`partial-clifford` level (the default) makes one, in two steps:

1. Phases on the same parity are merged, which removes T states.
2. Clifford spiders are removed by local complementation and pivoting, but
   only where that adds no wires.

On 120 circuits of up to 300 gates it packed 15.9% smaller than plain fusion.
Making 14 diagrams and packing the one with the fewest spiders and wires gave
16.2%, and always the best of them 18.2%, so one fixed setting is used.

## Why PyZX and not QuiZX

QuiZX (0.4) simplifies much faster, but it cannot find a flow, which every
diagram here needs, and its Python package only simplifies whole diagrams, so
it cannot stop where wires would grow. The rewriting that was slow in PyZX is
now our own (`zx_rewrite.py`); PyZX still reads circuits and finds flows.
