// The compiler in the browser, beside the page (site.js): Python by Pyodide,
// the Rust core as WebAssembly (crates/weave-web), and boot.py on top.
const here = new URL("./", import.meta.url);
const bytes = async (path) => {
  const r = await fetch(new URL(path, here));
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
};

/** The core's `call`: the answer after "=", or what went wrong after "!". */
function coreCall({ memory, weave_alloc: alloc, weave_free: free, weave_call: call }) {
  const enc = new TextEncoder(), dec = new TextDecoder();
  const put = (text) => { const b = enc.encode(text), p = alloc(b.length); new Uint8Array(memory.buffer).set(b, p); return [p, b.length]; };
  return (name, args) => {
    const r = BigInt.asUintN(64, call(...put(name), ...put(args)));
    const at = Number(r & 0xffffffffn), n = Number(r >> 32n);
    const text = dec.decode(new Uint8Array(memory.buffer, at, n));
    free(at, n);
    return text;
  };
}

const ready = (async () => {
  const parts = JSON.parse(new TextDecoder().decode(await bytes("parts.json")));
  const pyodide = new URL(parts.pyodide, here).href;
  const [py, core, app, ...wheels] = await Promise.all([
    import(`${pyodide}pyodide.mjs`).then((m) => m.loadPyodide({ indexURL: pyodide })),
    bytes("core.wasm"), bytes("app.zip"), ...parts.wheels.map(bytes)]);
  globalThis.core = coreCall((await WebAssembly.instantiate(core, {})).instance.exports);
  globalThis.post = (job) => postMessage({ job });
  for (const w of wheels) py.unpackArchive(w, "whl");
  py.unpackArchive(app, "zip", { extractDir: "/app" });
  py.runPython('import sys; sys.path[:0] = ["/app/site", "/app/python"]');
  return py.pyimport("boot").ask;
})();
ready.then(() => postMessage({ ready: true }), (e) => postMessage({ failed: e.message }));

onmessage = async ({ data: { id, what, args } }) => {
  try { const ask = await ready; postMessage({ id, out: ask(what, args) }); }
  catch (e) { postMessage({ id, error: String(e.message).trim().split("\n").pop() }); }
};
