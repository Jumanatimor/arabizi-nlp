"""Live demo: Franco-Arabic (Arabizi) -> Egyptian Arabic.

Runs a small local web page (Python standard library only, works offline) on top of the trained models.

    python demo/app.py                 # opens http://127.0.0.1:8000 in the browser
    python demo/app.py --port 8080 --no-browser
    python demo/app.py --cli           # terminal-only fallback: type Franco, get Arabic

Models: our final system, the ensemble of cont_wide_v2 + cont_wide_s2 (BiLSTM + attention) and cont_full_47M
(Transformer), decoded together (averaged probabilities). Each of the three can also be chosen alone.
Same pipeline as the competition submission: normalize_franco (configs/normalize.json) -> char seq2seq -> Arabic,
line by line.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
os.chdir(ROOT)  # vocab / config loaders use repo-relative paths

from normalize import load_config, normalize_franco  # noqa: E402
from train_bilstm import build_model, load_vocabs, transliterate_lines  # noqa: E402

from ensemble import EnsembleModel  # noqa: E402

ENSEMBLE_RUNS = ["cont_wide_v2", "cont_wide_s2", "cont_full_47M"]
MODELS = {
    "ensemble": {"name": "Ensemble of 3 models", "tag": "best"},
    "cont_wide_v2": {"name": "BiLSTM + attention (wide_v2)", "tag": ""},
    "cont_wide_s2": {"name": "BiLSTM + attention (wide_s2)", "tag": ""},
    "cont_full_47M": {"name": "Transformer (47M)", "tag": ""},
}
DEFAULT = "ensemble"
MAX_CHARS = 5000

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VS, VT = load_vocabs()
NORM_CFG = load_config(os.path.join(ROOT, "configs", "normalize.json"))
_loaded: dict[str, tuple] = {}
_lock = threading.Lock()


def _load_one(run: str):
    ck = torch.load(os.path.join(ROOT, "models", run, "weights.pt"), map_location=DEVICE, weights_only=True)
    args = argparse.Namespace(**ck["args"])
    model = build_model(args, VS, VT).to(DEVICE)
    # weights.pt stores 16-bit weights; the model runs in 32-bit
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()})
    model.eval()
    return model, args


def get_model(run: str):
    """One model, or the ensemble ("ensemble"): the three models write each character together."""
    with _lock:
        for r in (ENSEMBLE_RUNS if run == "ensemble" else [run]):
            if r not in _loaded:
                _loaded[r] = _load_one(r)
        if run == "ensemble" and run not in _loaded:
            _loaded[run] = (EnsembleModel([_loaded[r][0] for r in ENSEMBLE_RUNS]), _loaded[ENSEMBLE_RUNS[0]][1])
        return _loaded[run]


def transliterate(text: str, run: str = DEFAULT, beam: int = 3) -> dict:
    model, args = get_model(run)
    t0 = time.perf_counter()
    raw_lines = text.replace("\r\n", "\n").split("\n")
    out_lines = []
    for raw in raw_lines:  # keep the user's line layout, including blank lines
        norm = normalize_franco(raw, NORM_CFG).strip()
        if not norm:
            out_lines.append("")
            continue
        with _lock:
            out_lines.append(transliterate_lines(model, [norm], VS, VT, DEVICE, args.max_len, beam=beam)[0])
    return {"arabic": "\n".join(out_lines), "ms": round((time.perf_counter() - t0) * 1000), "model": run}


# ---------------------------------------------------------------------------
# Web page
# ---------------------------------------------------------------------------
PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Franco → Arabic · Egyptian Arabizi Transliteration</title>
<style>
  :root{
    --bg:#f6f5f1; --card:#ffffff; --ink:#1d1d1b; --muted:#6b6a65; --line:#e4e2db;
    --accent:#0f766e; --accent-soft:#e6f2f0; --warn:#b45309;
  }
  @media (prefers-color-scheme: dark){
    :root{ --bg:#141413; --card:#1e1e1c; --ink:#ecebe6; --muted:#9b9a94; --line:#2f2f2c;
           --accent:#2dd4bf; --accent-soft:#16302d; }
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--ink);
       font:16px/1.5 "Segoe UI",system-ui,-apple-system,Roboto,sans-serif}
  .wrap{max-width:1120px;margin:0 auto;padding:40px 24px 32px}
  header{display:flex;justify-content:space-between;align-items:flex-end;gap:24px;flex-wrap:wrap;margin-bottom:28px}
  .eyebrow{font-size:13px;letter-spacing:.08em;text-transform:uppercase;color:var(--accent);font-weight:600}
  h1{margin:4px 0 6px;font-size:34px;line-height:1.15;font-weight:700}
  .sub{color:var(--muted);margin:0;max-width:640px}
  .stats{display:flex;gap:10px}
  .stat{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:10px 16px;min-width:108px}
  .stat b{display:block;font-size:22px;font-variant-numeric:tabular-nums}
  .stat span{font-size:12px;color:var(--muted)}

  .controls{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-bottom:14px}
  select,button{font:inherit;color:inherit}
  select{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:8px 12px}
  label.chk{display:flex;align-items:center;gap:6px;color:var(--muted);font-size:14px;cursor:pointer}
  .spacer{flex:1}
  .btn{background:var(--accent);color:#fff;border:0;border-radius:10px;padding:10px 22px;font-weight:600;cursor:pointer}
  @media (prefers-color-scheme: dark){ .btn{color:#062b27} }
  .btn:disabled{opacity:.55;cursor:wait}
  .kbd{font-size:12px;color:var(--muted)}

  .panes{display:grid;grid-template-columns:1fr 1fr;gap:16px}
  @media (max-width:820px){ .panes{grid-template-columns:1fr} }
  .pane{background:var(--card);border:1px solid var(--line);border-radius:16px;display:flex;flex-direction:column;min-height:300px}
  .pane-h{display:flex;justify-content:space-between;align-items:center;padding:12px 18px;border-bottom:1px solid var(--line);
          font-size:13px;color:var(--muted);font-weight:600;letter-spacing:.03em}
  .pane-h .lang{color:var(--ink)}
  textarea{flex:1;border:0;outline:0;resize:none;background:transparent;color:var(--ink);padding:18px;
           font:20px/1.7 "Segoe UI",system-ui,sans-serif;min-height:240px}
  .out{flex:1;padding:18px;direction:rtl;text-align:right;white-space:pre-wrap;
       font:26px/1.75 "Segoe UI","Noto Naskh Arabic","Tahoma",sans-serif}
  .out.empty{color:var(--muted);font-size:18px}
  .ghost{background:none;border:0;color:var(--muted);cursor:pointer;font-size:13px;padding:2px 6px;border-radius:6px}
  .ghost:hover{background:var(--accent-soft);color:var(--accent)}
  .meta{font-variant-numeric:tabular-nums}

  .examples{margin-top:22px}
  .examples h3,.compare h3{font-size:13px;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);margin:0 0 10px}
  .chips{display:flex;flex-wrap:wrap;gap:8px}
  .chip{background:var(--card);border:1px solid var(--line);border-radius:999px;padding:6px 14px;cursor:pointer;font-size:15px}
  .chip:hover{border-color:var(--accent);color:var(--accent)}

  .compare{margin-top:26px;display:none}
  .compare table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:12px;overflow:hidden}
  .compare th,.compare td{padding:12px 16px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
  .compare th{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.06em;font-weight:600}
  .compare td.ar{direction:rtl;text-align:right;font-size:20px;white-space:pre-wrap}
  .compare tr:last-child td{border-bottom:0}
  .badge{display:inline-block;background:var(--accent-soft);color:var(--accent);border-radius:6px;font-size:11px;
         padding:1px 7px;margin-left:6px;font-weight:700;text-transform:uppercase}
  .diff{background:rgba(180,83,9,.16);border-radius:4px}

  .how{margin-top:30px;display:flex;gap:10px;align-items:center;flex-wrap:wrap;color:var(--muted);font-size:14px}
  .step{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:6px 12px;color:var(--ink)}
  footer{margin-top:28px;color:var(--muted);font-size:13px}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <div class="eyebrow">CMPS454 · NLP Project</div>
      <h1>Franco → Egyptian Arabic</h1>
      <p class="sub">Character-level neural transliteration of Egyptian Arabizi (Latin letters + digits like 2, 3, 5, 7)
        into Arabic script, keeping the dialect.</p>
    </div>
  </header>

  <div class="controls">
    <select id="model" aria-label="Model"></select>
    <select id="beam" aria-label="Decoding">
      <option value="5">Beam search (k=5)</option>
      <option value="3" selected>Beam search (k=3)</option>
      <option value="1">Greedy</option>
    </select>
    <label class="chk"><input type="checkbox" id="cmp"> Compare all models</label>
    <span class="spacer"></span>
    <span class="kbd">Ctrl + Enter</span>
    <button class="btn" id="go">Transliterate</button>
  </div>

  <div class="panes">
    <div class="pane">
      <div class="pane-h"><span class="lang">FRANCO (ARABIZI)</span>
        <button class="ghost" id="clear">Clear</button></div>
      <textarea id="src" spellcheck="false" placeholder="Type Franco here, e.g.  ezayak 3amel eh?"></textarea>
    </div>
    <div class="pane">
      <div class="pane-h"><span class="lang">EGYPTIAN ARABIC</span>
        <span><span class="meta" id="meta"></span> <button class="ghost" id="copy">Copy</button></span></div>
      <div class="out empty" id="out">The Arabic appears here</div>
    </div>
  </div>

  <div class="compare" id="cmpbox">
    <h3>Model comparison <span style="text-transform:none;letter-spacing:0">· words that differ from the ensemble are highlighted</span></h3>
    <table><thead><tr><th style="width:30%">Model</th><th>Output</th></tr></thead>
      <tbody id="cmprows"></tbody></table>
  </div>

  <div class="examples">
    <h3>Try an example</h3>
    <div class="chips" id="chips"></div>
  </div>

  <div class="how">
    <span>Pipeline:</span>
    <span class="step">Franco text</span> →
    <span class="step">Normalization</span> →
    <span class="step">Char encoder</span> →
    <span class="step">Attention decoder</span> →
    <span class="step">Arabic text</span>
  </div>
  <footer>Trained only on the course dataset (≈543k articles, aligned line by line). No external data or dictionaries.
    Runs locally on <span id="dev"></span>.</footer>
</div>

<script>
const MODELS = __MODELS__;
const EXAMPLES = [
  "ezayak ya sa7by 3amel eh?",
  "ana kwayes el7amdolellah",
  "enta fein? ana mestaneek odam el gam3a",
  "el emti7an kan s3b awy bas 3adet",
  "momken tb3atly el slides el naharda?",
  "wa7ashtny awy, nefsy ashofak",
  "yalla bina nrou7 nakol ma7shy",
  "el gaw 7ar awy enaharda w mafeesh takyeef"
];
const $ = id => document.getElementById(id);
$("dev").textContent = "__DEVICE__";

for (const [run, m] of Object.entries(MODELS)) {
  const o = document.createElement("option");
  o.value = run; o.textContent = m.name + (m.tag ? "  (best)" : "");
  $("model").appendChild(o);
}
for (const ex of EXAMPLES) {
  const c = document.createElement("button");
  c.className = "chip"; c.textContent = ex;
  c.onclick = () => { $("src").value = ex; run(); };
  $("chips").appendChild(c);
}
$("model").onchange = () => {
  if ($("src").value.trim()) run();
};
$("beam").onchange = () => { if ($("src").value.trim()) run(); };
$("cmp").onchange = () => { $("cmpbox").style.display = $("cmp").checked ? "block" : "none"; if ($("src").value.trim()) run(); };
$("go").onclick = () => run();
$("clear").onclick = () => { $("src").value = ""; setOut(""); $("meta").textContent = ""; $("cmprows").innerHTML = ""; $("src").focus(); };
$("copy").onclick = async () => {
  const t = $("out").classList.contains("empty") ? "" : $("out").textContent;
  if (!t) return;
  await navigator.clipboard.writeText(t);
  $("copy").textContent = "Copied"; setTimeout(() => $("copy").textContent = "Copy", 1200);
};
$("src").addEventListener("keydown", e => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); run(); } });

function setOut(t) {
  const o = $("out");
  if (t) { o.textContent = t; o.classList.remove("empty"); }
  else { o.textContent = "The Arabic appears here"; o.classList.add("empty"); }
}
async function call(text, model, beam) {
  const r = await fetch("/api/transliterate", {method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({text, model, beam})});
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}
function esc(s) { return s.replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c])); }
function highlight(text, ref) {
  const refLines = ref.split("\n");
  return text.split("\n").map((line, i) => {
    const rw = new Set((refLines[i] || "").split(" "));
    return line.split(" ").map(w => rw.has(w) ? esc(w) : `<span class="diff">${esc(w)}</span>`).join(" ");
  }).join("\n");
}
let busy = false;
async function run() {
  const text = $("src").value;
  if (!text.trim() || busy) return;
  busy = true; $("go").disabled = true; $("meta").textContent = "translating…";
  const beam = +$("beam").value, model = $("model").value;
  try {
    const j = await call(text, model, beam);
    setOut(j.arabic);
    $("meta").textContent = j.ms + " ms";
    if ($("cmp").checked) {
      const rows = [];
      for (const run of Object.keys(MODELS)) rows.push([run, run === model ? j : await call(text, run, beam)]);
      const ref = rows.find(r => r[0] === "ensemble")[1].arabic;
      $("cmprows").innerHTML = rows.map(([run, r]) => {
        const m = MODELS[run];
        return `<tr><td>${m.name}${m.tag ? '<span class="badge">best</span>' : ""}</td>` +
               `<td class="ar">${run === "ensemble" ? esc(r.arabic) : highlight(r.arabic, ref)}</td></tr>`;
      }).join("");
    }
  } catch (e) {
    setOut(""); $("meta").textContent = "error: " + e.message;
  } finally { busy = false; $("go").disabled = false; }
}
$("src").focus();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # keep the terminal clean during the presentation
        pass

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj: dict):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            dev = "GPU (" + torch.cuda.get_device_name(0) + ")" if DEVICE.type == "cuda" else "CPU"
            html = PAGE.replace("__MODELS__", json.dumps(MODELS)).replace("__DEVICE__", dev)
            self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path != "/api/transliterate":
            return self._json(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            text = str(req.get("text", ""))[:MAX_CHARS]
            run = req.get("model", DEFAULT)
            if run not in MODELS:
                return self._json(400, {"error": f"unknown model {run}"})
            beam = max(1, min(5, int(req.get("beam", 3))))
            self._json(200, transliterate(text, run, beam))
        except Exception as e:  # show the error in the page instead of a broken connection
            self._json(500, {"error": str(e)})


def cli(run: str, beam: int):
    print(f"Franco -> Arabic  ({MODELS[run]['name']}).  Empty line or Ctrl+C to quit.\n")
    while True:
        try:
            line = input("franco> ")
        except (EOFError, KeyboardInterrupt):
            break
        if not line.strip():
            break
        r = transliterate(line, run, beam)
        print(f"arabic> {r['arabic']}    ({r['ms']} ms)\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--cli", action="store_true", help="terminal mode instead of the web page")
    ap.add_argument("--model", default=DEFAULT, choices=list(MODELS))
    ap.add_argument("--beam", type=int, default=3)
    a = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Arabic in the Windows console

    print("Loading models ...", end=" ", flush=True)
    for run in MODELS:
        get_model(run)
    transliterate("warmup", a.model, 1)
    print(f"done ({DEVICE.type.upper()}).")

    if a.cli:
        return cli(a.model, a.beam)

    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    url = f"http://{a.host}:{a.port}"
    print(f"Demo running at {url}   (Ctrl+C to stop)")
    if not a.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
