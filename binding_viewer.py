import argparse
import glob
import html
import json
import os
import sys
import webbrowser
from pathlib import Path
import csv


# ─── File discovery ──────────────────────────────────────────────────────────

def find_files(info_file: str):
    with open(info_file, newline='') as file:
      reader = csv.reader(file, delimiter=',')
      next(reader)
      struct_files = []
      fasta_files = []
      for row in reader:
          struct_files.append(Path(row[2]))
          fasta_files.append(Path(row[1]))
    return struct_files, fasta_files


# ─── FASTA parsing ──────────────────────────────────────────────────────────

def parse_fasta(fasta_path: Path):
    lines = [l.strip() for l in open(fasta_path) if l.strip()]
    if len(lines) < 3:
        sys.exit("Error: FASTA file must have 3 non-empty lines (ID, sequence, mask).")

    protein_id = lines[0].lstrip(">").strip()
    sequence = lines[1]
    mask = lines[2]

    if len(sequence) != len(mask):
        sys.exit(
            f"Error: Sequence length ({len(sequence)}) != mask length ({len(mask)})."
        )
    if not set(mask).issubset({"0", "1"}):
        sys.exit("Error: Mask must contain only '0' and '1' characters.")

    hotspot_indices = [i for i, ch in enumerate(mask) if ch == "1"]
    return protein_id, sequence, hotspot_indices


# ─── HTML generation ─────────────────────────────────────────────────────────

def build_html(
    structure_text: str,
    file_format: str,
    protein_id: str,
    sequence: str,
    hotspot_indices: list[int],
    color_normal: str,
    color_hotspot: str,
) -> str:
    """Generate a self-contained HTML page with 3Dmol.js viewer."""

    # Build the list of hotspot residue numbers (1-indexed for 3Dmol)
    hotspot_resi = [i + 1 for i in hotspot_indices]
    hotspot_residues_json = json.dumps(hotspot_resi)
    hotspot_aa_json = json.dumps(
        [{"resi": i + 1, "aa": sequence[i]} for i in hotspot_indices]
    )

    total = len(sequence)
    n_hot = len(hotspot_indices)

    # Escape the structure for embedding in JS
    structure_escaped = json.dumps(structure_text)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Protein Viewer — {html.escape(protein_id)}</title>
<script src="https://3Dmol.org/build/3Dmol-min.js"></script>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link href="https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Instrument+Sans:wght@400;600;700&display=swap" rel="stylesheet" />
<style>
  :root {{
    --c-bg:        #FFFFFF;
    --c-surface:   #F6F8FA;
    --c-border:    #D0D7DE;
    --c-text:      #1F2328;
    --c-text-dim:  #656D76;
    --c-normal:    {color_normal};
    --c-hotspot:   {color_hotspot};
    --c-accent:    {color_hotspot};
    --c-viewer-bg: #FFFFFF;
  }}
  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: 'Instrument Sans', sans-serif;
    background: var(--c-bg);
    color: var(--c-text);
    height: 100vh;
    height: 100dvh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }}

  /* ── Header ── */
  header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 16px 28px;
    border-bottom: 1px solid var(--c-border);
    background: var(--c-surface);
    flex-wrap: wrap;
    gap: 12px;
  }}
  header h1 {{
    font-size: 18px;
    font-weight: 700;
    letter-spacing: -0.3px;
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  header h1 span.tag {{
    font-family: 'DM Mono', monospace;
    font-size: 12px;
    font-weight: 500;
    padding: 3px 8px;
    border-radius: 4px;
    background: color-mix(in srgb, var(--c-accent) 14%, transparent);
    color: var(--c-accent);
  }}
  .stats {{
    display: flex;
    gap: 20px;
    font-size: 13px;
    color: var(--c-text-dim);
    font-family: 'DM Mono', monospace;
  }}
  .stats b {{ color: var(--c-text); font-weight: 500; }}

  /* ── Layout ── */
  .main-wrap {{
    display: flex;
    flex: 1;
    min-height: 0;
    overflow: hidden;
  }}

  /* ── Viewer ── */
  .viewer-col {{
    flex: 1;
    display: flex;
    flex-direction: column;
    min-width: 0;
  }}
  #viewer-container {{
    flex: 1;
    position: relative;
    min-height: 0;
    background: var(--c-viewer-bg);
  }}

  /* ── Sidebar ── */
  .sidebar {{
    width: min(300px, 40vw);
    background: var(--c-surface);
    border-left: 1px solid var(--c-border);
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }}
  .sidebar-head {{
    padding: 16px 18px 12px;
    border-bottom: 1px solid var(--c-border);
    font-weight: 700;
    font-size: 14px;
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .sidebar-head .dot {{
    width: 8px; height: 8px;
    border-radius: 50%;
    background: var(--c-hotspot);
    display: inline-block;
  }}
  .hotspot-list {{
    flex: 1;
    overflow-y: auto;
    padding: 6px 0;
  }}
  .hotspot-list::-webkit-scrollbar {{ width: 5px; }}
  .hotspot-list::-webkit-scrollbar-thumb {{ background: var(--c-border); border-radius: 3px; }}
  .hs-item {{
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 8px 18px;
    cursor: pointer;
    font-size: 13px;
    font-family: 'DM Mono', monospace;
    transition: background 0.15s;
  }}
  .hs-item:hover {{ background: color-mix(in srgb, var(--c-hotspot) 8%, transparent); }}
  .hs-item .badge {{
    width: 28px; height: 28px;
    border-radius: 6px;
    display: flex; align-items: center; justify-content: center;
    font-weight: 600;
    font-size: 12px;
    background: color-mix(in srgb, var(--c-hotspot) 15%, transparent);
    color: var(--c-hotspot);
    flex-shrink: 0;
  }}
  .hs-item .resi-num {{ color: var(--c-text-dim); margin-left: auto; font-size: 11px; }}

  /* ── Controls bar ── */
  .controls {{
    padding: 10px 28px;
    border-top: 1px solid var(--c-border);
    background: var(--c-surface);
    display: flex;
    align-items: center;
    gap: 14px;
    flex-wrap: wrap;
  }}
  .controls label {{
    font-size: 12px;
    color: var(--c-text-dim);
    display: flex;
    align-items: center;
    gap: 6px;
  }}
  .controls input[type="color"] {{
    border: 1px solid var(--c-border);
    background: var(--c-bg);
    border-radius: 4px;
    width: 28px; height: 22px;
    cursor: pointer;
    padding: 1px;
  }}
  .controls button {{
    font-family: 'Instrument Sans', sans-serif;
    font-size: 12px;
    font-weight: 600;
    padding: 5px 14px;
    border-radius: 6px;
    border: 1px solid var(--c-border);
    background: var(--c-bg);
    color: var(--c-text);
    cursor: pointer;
    transition: background 0.15s, border-color 0.15s;
  }}
  .controls button:hover {{
    background: color-mix(in srgb, var(--c-accent) 10%, var(--c-bg));
    border-color: var(--c-accent);
  }}
  .controls button.btn-save {{
    background: var(--c-accent);
    color: #fff;
    border-color: var(--c-accent);
  }}
  .controls button.btn-save:hover {{
    opacity: 0.85;
  }}
  .controls .sep {{
    width: 1px;
    height: 20px;
    background: var(--c-border);
  }}

  /* ── Sequence bar ── */
  .seq-bar {{
    border-top: 1px solid var(--c-border);
    background: var(--c-surface);
    padding: 12px 28px;
    max-height: min(180px, 30vh);
    overflow-y: auto;
  }}
  .seq-bar h3 {{
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: var(--c-text-dim);
    margin-bottom: 8px;
  }}
  .seq-track {{
    display: flex;
    flex-wrap: wrap;
    gap: 1px;
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    line-height: 1;
  }}
  .seq-track .r {{
    width: 12px; height: 16px;
    display: flex; align-items: center; justify-content: center;
    border-radius: 2px;
    cursor: pointer;
    transition: transform 0.1s;
  }}
  .seq-track .r:hover {{ transform: scaleY(1.5); }}
  .seq-track .r.hot {{
    background: color-mix(in srgb, var(--c-hotspot) 60%, transparent);
    color: #fff;
  }}
  .seq-track .r.norm {{
    background: color-mix(in srgb, var(--c-normal) 18%, transparent);
    color: var(--c-text-dim);
  }}

  /* ── Tooltip ── */
  #tooltip {{
    display: none;
    position: fixed;
    pointer-events: none;
    background: var(--c-surface);
    border: 1px solid var(--c-border);
    padding: 5px 10px;
    border-radius: 6px;
    font-size: 12px;
    font-family: 'DM Mono', monospace;
    color: var(--c-text);
    z-index: 999;
    box-shadow: 0 4px 16px rgba(0,0,0,0.10);
  }}

  /* ── Save toast ── */
  #save-toast {{
    display: none;
    position: fixed;
    bottom: 28px;
    left: 50%;
    transform: translateX(-50%);
    background: var(--c-text);
    color: var(--c-bg);
    padding: 10px 22px;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 600;
    z-index: 1000;
    box-shadow: 0 6px 24px rgba(0,0,0,0.18);
    animation: toastIn 0.3s ease;
  }}
  @keyframes toastIn {{
    from {{ opacity: 0; transform: translateX(-50%) translateY(12px); }}
    to   {{ opacity: 1; transform: translateX(-50%) translateY(0); }}
  }}
</style>
</head>
<body>

<header>
  <h1>
    {html.escape(protein_id)}
    <span class="tag">cartoon</span>
  </h1>
  <div class="stats">
    <span>Residues <b>{total}</b></span>
    <span>Hotspots <b>{n_hot}</b></span>
    <span>Coverage <b>{n_hot*100/total:.1f}%</b></span>
  </div>
</header>

<div class="main-wrap">
  <div class="viewer-col">
    <div id="viewer-container"></div>
    <div class="controls">
      <label>Normal <input type="color" id="pick-normal" value="{color_normal}" /></label>
      <label>Hotspot <input type="color" id="pick-hotspot" value="{color_hotspot}" /></label>
      <span class="sep"></span>
      <button id="btn-reset">Reset view</button>
      <button id="btn-labels">Toggle labels</button>
      <button id="btn-spin">Spin</button>
      <span class="sep"></span>
      <button id="btn-save" class="btn-save">&#x2913; Save PNG</button>
    </div>
    <div class="seq-bar">
      <h3>Sequence coverage</h3>
      <div class="seq-track" id="seq-track"></div>
    </div>
  </div>

  <div class="sidebar">
    <div class="sidebar-head"><span class="dot"></span> Hotspot residues</div>
    <div class="hotspot-list" id="hotspot-list"></div>
  </div>
</div>

<div id="tooltip"></div>
<div id="save-toast"></div>

<script>
// ── Data ──
const structureData = {structure_escaped};
const fileFormat   = "{file_format}";
const hotspotResi  = {hotspot_residues_json};
const hotspotAA    = {hotspot_aa_json};
const sequence     = {json.dumps(sequence)};
const proteinId    = {json.dumps(protein_id)};

let colorNormal  = "{color_normal}";
let colorHotspot = "{color_hotspot}";
let labelsOn     = true;
let spinning     = false;
let viewer;

const VIEWER_BG = "#FFFFFF";

// ── Init viewer ──
function initViewer() {{
  const el = document.getElementById("viewer-container");
  viewer = $3Dmol.createViewer(el, {{
    backgroundColor: VIEWER_BG,
    antialias: true,
  }});
  viewer.addModel(structureData, fileFormat);
  applyStyle();
  viewer.zoomTo();
  viewer.zoom(0.8);
  viewer.render();

  // hover callback
  viewer.setHoverable({{}}, true,
    function(atom, v, ev, container) {{
      if (!atom) return;
      const tip = document.getElementById("tooltip");
      tip.textContent = atom.resn + " " + atom.resi + " (chain " + atom.chain + ")";
      tip.style.display = "block";
      tip.style.left = (ev.clientX + 14) + "px";
      tip.style.top  = (ev.clientY + 14) + "px";
    }},
    function() {{
      document.getElementById("tooltip").style.display = "none";
    }}
  );
}}

function applyStyle() {{
  viewer.removeAllLabels();

  // normal residues – cartoon
  viewer.setStyle({{}}, {{
    cartoon: {{ color: colorNormal, opacity: 0.92 }}
  }});

  // hotspot residues – cartoon with hotspot color
  hotspotResi.forEach(r => {{
    viewer.setStyle({{ resi: r }}, {{
      cartoon: {{ color: colorHotspot }},
    }});
  }});

  // hotspot labels
  if (labelsOn) {{
    hotspotAA.forEach(h => {{
      viewer.addLabel(h.aa + h.resi, {{
        position: {{ resi: h.resi }},
        backgroundColor: "rgba(0,0,0,0.55)",
        fontColor: colorHotspot,
        fontSize: 12,
        borderRadius: 4,
        padding: 3,
        showBackground: true,
      }});
    }});
  }}

  viewer.render();
}}

// ─────────────────────────────────────────────────────────────────────────────
// Save PNG with TRANSPARENT background
// ─────────────────────────────────────────────────────────────────────────────
function savePNG() {{
  // 1. Temporarily set background to fully transparent
  viewer.setBackgroundColor(VIEWER_BG, 0);
  viewer.render();

  // 2. Capture current canvas as PNG data-URI (preserves alpha channel)
  const uri = viewer.pngURI();

  // 3. Restore the normal white background
  viewer.setBackgroundColor(VIEWER_BG, 1);
  viewer.render();

  // 4. Create a hidden <a> and trigger download
  const link = document.createElement("a");
  link.download = proteinId.replace(/[^a-zA-Z0-9_\\-]/g, "_") + "_transparent.png";
  link.href = uri;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);

  // 5. Show a brief confirmation toast
  const toast = document.getElementById("save-toast");
  toast.textContent = "Saved " + link.download;
  toast.style.display = "block";
  setTimeout(() => {{ toast.style.display = "none"; }}, 2400);
}}

// ── Sidebar ──
function buildSidebar() {{
  const list = document.getElementById("hotspot-list");
  list.innerHTML = "";
  hotspotAA.forEach(h => {{
    const div = document.createElement("div");
    div.className = "hs-item";
    div.innerHTML = `<span class="badge">${{h.aa}}</span>` +
                    `Residue ${{h.resi}}` +
                    `<span class="resi-num">#${{h.resi}}</span>`;
    div.addEventListener("click", () => {{
      viewer.zoomTo({{ resi: h.resi }}, 800);
      viewer.render();
    }});
    list.appendChild(div);
  }});
}}

// ── Sequence bar ──
function buildSeqTrack() {{
  const track = document.getElementById("seq-track");
  track.innerHTML = "";
  const hotSet = new Set(hotspotResi);
  for (let i = 0; i < sequence.length; i++) {{
    const span = document.createElement("span");
    const resi = i + 1;
    span.className = "r " + (hotSet.has(resi) ? "hot" : "norm");
    span.textContent = sequence[i];
    span.title = sequence[i] + resi;
    span.addEventListener("click", () => {{
      viewer.zoomTo({{ resi: resi }}, 600);
      viewer.render();
    }});
    track.appendChild(span);
  }}
}}

// ── Controls ──
document.getElementById("pick-normal").addEventListener("input", e => {{
  colorNormal = e.target.value;
  applyStyle();
}});
document.getElementById("pick-hotspot").addEventListener("input", e => {{
  colorHotspot = e.target.value;
  document.documentElement.style.setProperty("--c-hotspot", colorHotspot);
  document.documentElement.style.setProperty("--c-accent", colorHotspot);
  applyStyle();
  buildSidebar();
  buildSeqTrack();
}});
document.getElementById("btn-reset").addEventListener("click", () => {{
  viewer.zoomTo();
  viewer.zoom(0.8);
  viewer.render();
}});
document.getElementById("btn-labels").addEventListener("click", () => {{
  labelsOn = !labelsOn;
  applyStyle();
}});
document.getElementById("btn-spin").addEventListener("click", () => {{
  spinning = !spinning;
  viewer.spin(spinning);
}});
document.getElementById("btn-save").addEventListener("click", () => {{
  savePNG();
}});

// ── Boot ──
window.addEventListener("DOMContentLoaded", () => {{
  initViewer();
  buildSidebar();
  buildSeqTrack();
}});
</script>
</body>
</html>"""


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Protein Hotspot Viewer - cartoon 3D visualization"
    )
    parser.add_argument("--save_dir")
    parser.add_argument("--task_info", help="Task info file")
    parser.add_argument(
        "--color-normal",
        default="#5A9BD5",
        help="Hex color for normal residues (default: #5A9BD5)",
    )
    parser.add_argument(
        "--color-hotspot",
        default="#E84855",
        help="Hex color for hotspot residues (default: #E84855)",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Don't auto-open the browser",
    )
    args = parser.parse_args()

    # 1. Find files
    struct_paths, fasta_paths = find_files(args.task_info)
    for struct_path, fasta_path in zip(struct_paths, fasta_paths):
        file_format = "cif" if struct_path.suffix.lower() == ".cif" else "pdb"

        # 2. Parse FASTA
        protein_id, sequence, hotspot_indices = parse_fasta(fasta_path)
        print(f"Protein : {protein_id}")
        print(f"Residues: {len(sequence)}  |  Hotspots: {len(hotspot_indices)}")

        # 3. Read structure
        structure_text = struct_path.read_text()

        # 4. Build HTML
        html_content = build_html(
            structure_text=structure_text,
            file_format=file_format,
            protein_id=protein_id,
            sequence=sequence,
            hotspot_indices=hotspot_indices,
            color_normal=args.color_normal,
            color_hotspot=args.color_hotspot,
        )

        # 5. Write & open
        out_path = Path(args.save_dir) / "viewer.html"
        out_path.write_text(html_content, encoding="utf-8")
        print(f"Viewer  : {out_path.resolve()}")

        if not args.no_open:
            webbrowser.open(out_path.resolve().as_uri())


if __name__ == "__main__":
    main()
