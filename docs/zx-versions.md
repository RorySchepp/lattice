# Several ZX diagrams, one pack

A circuit has many equal ZX diagrams, and some pack much smaller. The `auto`
level (the default) makes up to 14 and packs one:

1. Phases on the same parity are merged, which removes T states.
2. Clifford spiders are removed by local complementation and pivoting, the
   removal that adds the fewest wires first, stopping at different limits.
3. Versions without a flow are dropped, and the one with the fewest spiders
   and wires together is packed.

On 108 circuits not used for training, against plain fusion:

| | volume |
|---|---:|
| all Clifford spiders removed (PyZX, the `clifford` level) | -13.8% |
| **fewest spiders and wires (the default)** | **-17.9%** |
| a trained judge (260 circuits) | -17.7% |
| always the best version | -20.0% |

The trained judge was no better than counting, so none is installed. To train
one on more circuits:

```bash
weave-zx-model run -o runs/zx
```

`runs/zx/test.md` ends in **PASS** when it beats counting. Then put
`judge.json` in `models/zx/` and it is used by itself.

## Why PyZX and not QuiZX

QuiZX (0.4) simplifies much faster, but it cannot find a flow, which every
diagram here needs, and its Python package only simplifies whole diagrams, so
it cannot stop where wires would grow. The rewriting that was slow in PyZX is
now our own (`zx_versions.py`); PyZX still reads circuits and finds flows.
