//! The diagram file written by the front end (M0), and the sets derived from
//! its gflow that rules R10 and R13 need. See `docs/formats.md`.

use serde::Deserialize;

pub const FORMAT: &str = "lattice-diagram";
pub const VERSION: u32 = 1;

#[derive(Clone, Debug)]
pub struct Diagram {
    pub name: Option<String>,
    /// Phase `k * pi / 4` per spider.
    pub k: Vec<u8>,
    /// Wires between spiders: `(a, b, hadamard)`, `a < b`.
    pub wires: Vec<(u32, u32, bool)>,
    /// Per qubit: `(spider, hadamard)`.
    pub inputs: Vec<(u32, bool)>,
    pub outputs: Vec<(u32, bool)>,
    pub corr: Vec<Vec<u32>>,
    pub odd_corr: Vec<Vec<u32>>,

    // Derived.
    pub spider_wires: Vec<Vec<u32>>,
    pub spider_inputs: Vec<Vec<u32>>,
    pub spider_outputs: Vec<Vec<u32>>,
    pub is_output: Vec<bool>,
    /// R10: spiders `s` with `t in corr(s)`, per `t`.
    pub r10_preds: Vec<Vec<u32>>,
    pub r10_succ: Vec<Vec<u32>>,
    /// R13: spiders `s != v` with `v in corr(s) u Odd(corr(s))`, per non-output `v`.
    pub r13_preds: Vec<Vec<u32>>,
    pub r13_succ: Vec<Vec<u32>>,
}

#[derive(Deserialize)]
struct File {
    format: String,
    version: u32,
    #[serde(default)]
    source: Option<Source>,
    spiders: Vec<FSpider>,
    wires: Vec<FWire>,
    inputs: Vec<FBoundary>,
    outputs: Vec<FBoundary>,
    order: Vec<u32>,
    corr: Vec<Vec<u32>>,
    odd_corr: Vec<Vec<u32>>,
}

#[derive(Deserialize)]
struct Source {
    name: Option<String>,
}

#[derive(Deserialize)]
struct FSpider {
    id: u32,
    k: u8,
    /// `"Z"` (default) or `"X"`: a recoloured diagram (as the packer writes
    /// into a volume). Read back as all-Z: an X spider is a Z spider with a
    /// Hadamard on every leg.
    #[serde(default)]
    colour: Option<String>,
}

#[derive(Deserialize)]
struct FWire {
    a: u32,
    b: u32,
    hadamard: bool,
}

#[derive(Deserialize)]
struct FBoundary {
    qubit: u32,
    spider: u32,
    hadamard: bool,
}

impl Diagram {
    pub fn n(&self) -> usize {
        self.k.len()
    }

    pub fn needs_t(&self, s: u32) -> bool {
        self.k[s as usize] % 2 == 1
    }

    pub fn needs_s(&self, s: u32) -> bool {
        matches!(self.k[s as usize], 2 | 6)
    }

    /// The other end of wire `w` seen from spider `s`.
    pub fn other(&self, w: u32, s: u32) -> u32 {
        let (a, b, _) = self.wires[w as usize];
        if a == s {
            b
        } else {
            a
        }
    }

    /// All legs of a spider: wires, inputs and outputs.
    pub fn legs(&self, s: u32) -> usize {
        let s = s as usize;
        self.spider_wires[s].len() + self.spider_inputs[s].len() + self.spider_outputs[s].len()
    }

    pub fn from_json(text: &str) -> Result<Diagram, String> {
        let f: File = serde_json::from_str(text).map_err(|e| format!("not a diagram file: {e}"))?;
        if f.format != FORMAT || f.version != VERSION {
            return Err(format!("expected {FORMAT:?} version {VERSION}"));
        }
        let n = f.spiders.len();
        for (i, s) in f.spiders.iter().enumerate() {
            if s.id as usize != i || s.k > 7 {
                return Err(format!("spider {i}: ids must be 0..n-1 and k in 0..7"));
            }
        }
        if f.order != (0..n as u32).collect::<Vec<_>>() {
            return Err("order must be 0..n-1 (ids assigned in flow order)".into());
        }
        if f.corr.len() != n || f.odd_corr.len() != n {
            return Err("corr and odd_corr need one entry per spider".into());
        }
        let ok = |v: u32| (v as usize) < n;
        let mut x = vec![false; n];
        for (i, s) in f.spiders.iter().enumerate() {
            match s.colour.as_deref() {
                None | Some("Z") => {}
                Some("X") => x[i] = true,
                Some(c) => return Err(format!("spider {i}: colour {c:?} is not Z or X")),
            }
        }
        let mut wires = Vec::with_capacity(f.wires.len());
        for (j, w) in f.wires.iter().enumerate() {
            if !ok(w.a) || !ok(w.b) || w.a == w.b {
                return Err(format!("wire {j}: bad endpoints"));
            }
            let had = w.hadamard ^ x[w.a as usize] ^ x[w.b as usize];
            wires.push((w.a.min(w.b), w.a.max(w.b), had));
        }
        let bounds = |list: &[FBoundary], what: &str| -> Result<Vec<(u32, bool)>, String> {
            list.iter()
                .enumerate()
                .map(|(q, b)| {
                    if b.qubit as usize != q || !ok(b.spider) {
                        Err(format!(
                            "{what} {q}: qubits must be 0..q-1 with valid spiders"
                        ))
                    } else {
                        Ok((b.spider, b.hadamard ^ x[b.spider as usize]))
                    }
                })
                .collect()
        };
        let inputs = bounds(&f.inputs, "input")?;
        let outputs = bounds(&f.outputs, "output")?;
        if f.corr.iter().chain(&f.odd_corr).flatten().any(|&v| !ok(v)) {
            return Err("correction sets name unknown spiders".into());
        }

        let mut spider_wires = vec![vec![]; n];
        for (j, &(a, b, _)) in wires.iter().enumerate() {
            spider_wires[a as usize].push(j as u32);
            spider_wires[b as usize].push(j as u32);
        }
        let mut spider_inputs = vec![vec![]; n];
        for (q, &(s, _)) in inputs.iter().enumerate() {
            spider_inputs[s as usize].push(q as u32);
        }
        let mut spider_outputs = vec![vec![]; n];
        let mut is_output = vec![false; n];
        for (q, &(s, _)) in outputs.iter().enumerate() {
            spider_outputs[s as usize].push(q as u32);
            is_output[s as usize] = true;
        }
        let mut r10_preds = vec![vec![]; n];
        let mut r13_preds: Vec<Vec<u32>> = vec![vec![]; n];
        for s in 0..n {
            for &t in &f.corr[s] {
                r10_preds[t as usize].push(s as u32);
            }
            let mut targets: Vec<u32> = f.corr[s].iter().chain(&f.odd_corr[s]).copied().collect();
            targets.sort_unstable();
            targets.dedup();
            for v in targets {
                if v as usize != s && !is_output[v as usize] {
                    r13_preds[v as usize].push(s as u32);
                }
            }
        }
        let invert = |preds: &Vec<Vec<u32>>| {
            let mut succ = vec![vec![]; n];
            for (v, ps) in preds.iter().enumerate() {
                for &s in ps {
                    succ[s as usize].push(v as u32);
                }
            }
            succ
        };
        let r10_succ = invert(&r10_preds);
        let r13_succ = invert(&r13_preds);
        Ok(Diagram {
            name: f.source.and_then(|s| s.name),
            k: f.spiders.iter().map(|s| s.k).collect(),
            wires,
            inputs,
            outputs,
            corr: f.corr,
            odd_corr: f.odd_corr,
            spider_wires,
            spider_inputs,
            spider_outputs,
            is_output,
            r10_preds,
            r10_succ,
            r13_preds,
            r13_succ,
        })
    }
}
