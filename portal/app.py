from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse
import pandas as pd
import os
import glob
from pymatgen.core import Structure
from pydantic import BaseModel

app = FastAPI(title="Department MOF QSPR Database", version="3.6")

DB_PATH = os.path.expanduser("~/mofdb_cleaned/database/mof_ml_co2_ready.parquet")
CIF_DIR = os.path.expanduser("~/mofdb_cleaned/server/cif")

print("Initializing and loading Parquet database...")
df = pd.read_parquet(DB_PATH)
print(f"Database loaded successfully with {len(df)} records.")

class CIFRequest(BaseModel):
    mof_id: str

@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>Campus MOF QSPR & 3D Structure Database</title>
        <script src="https://cdnjs.cloudflare.com/ajax/libs/3Dmol/2.0.3/3Dmol-min.js"></script>
        <style>
            body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; padding: 20px; background: #f4f6f9; color: #333; }
            h1 { color: #1a73e8; margin-bottom: 5px; }
            p.subtitle { color: #666; margin-top: 0; margin-bottom: 20px; }
            .container { display: flex; gap: 20px; }
            .left-panel { flex: 1; display: flex; flex-direction: column; gap: 20px; }
            .right-panel { width: 500px; background: white; padding: 20px; border-radius: 8px; box-shadow: 0 4px 6px rgba(0,0,0,0.05); height: fit-content; position: sticky; top: 20px; }
            .card { background: white; padding: 20px; border-radius: 8px; box-shadow: 0 4px 6px rgba(0,0,0,0.05); }
            input, button { padding: 9px 12px; margin-right: 10px; font-size: 14px; border: 1px solid #ccc; border-radius: 4px; }
            input:focus { border-color: #1a73e8; outline: none; }
            button { background: #1a73e8; color: white; border: none; cursor: pointer; font-weight: 500; }
            button:hover { background: #1557b0; }
            .spin-btn { background: #34a853; width: 100%; margin-top: 15px; padding: 12px; font-size: 15px; font-weight: bold; border-radius: 6px; }
            .spin-btn:hover { background: #2e8b57; }
            table { width: 100%; border-collapse: collapse; margin-top: 10px; background: white; }
            th, td { border: 1px solid #e0e0e0; padding: 10px; text-align: left; font-size: 13px; }
            th { background: #1a73e8; color: white; position: sticky; top: 0; }
            tr:hover { background: #f1f3f4; cursor: pointer; }
            .table-container { max-height: 520px; overflow-y: auto; border: 1px solid #e0e0e0; border-radius: 4px; }
            #viewer { width: 100%; height: 420px; position: relative; border: 1px solid #ddd; border-radius: 6px; margin-top: 10px; background: #0b0f19; }
            .meta-info { font-size: 13px; line-height: 1.6; margin-top: 15px; background: #f8f9fa; padding: 12px; border-radius: 6px; border: 1px solid #e9ecef; }
        </style>
    </head>
    <body>
        <h1>Department MOF QSPR Database</h1>
        <p class="subtitle">High-performance computational screening & 3D crystal visualization network</p>
        
        <div class="container">
            <div class="left-panel">
                <div class="card">
                    <h3>Property Filters</h3>
                    <div style="display: flex; gap: 15px; align-items: center; flex-wrap: wrap;">
                        <div>
                            <label>Min Surface Area (m²/g): </label>
                            <input type="number" id="min_sa" value="0" style="width: 90px;">
                        </div>
                        <div>
                            <label>Min CO₂ Uptake (cm³/g): </label>
                            <input type="number" id="min_co2" value="0" style="width: 90px;">
                        </div>
                        <button onclick="searchMOFs()">Apply Filter</button>
                    </div>
                </div>
                
                <div class="card">
                    <h3 style="margin-top:0;">Search Results <span id="resultCount" style="font-size:12px; color:#666; font-weight:normal;"></span></h3>
                    <p style="font-size: 12px; color: #666; margin-top: -5px;">Click any row to load its 3D crystal structure and properties.</p>
                    <div class="table-container">
                        <table id="resultsTable">
                            <thead>
                                <tr><th>MOF ID</th><th>Formula</th><th>Surface Area</th><th>CO₂ Uptake</th></tr>
                            </thead>
                            <tbody></tbody>
                        </table>
                    </div>
                </div>
            </div>

            <div class="right-panel">
                <h3 style="margin-top:0;">3D Framework Visualizer</h3>
                <p id="selectedTitle" style="font-size: 13px; color: #666;">Select a structure from the table.</p>
                <div id="viewer"></div>
                <button class="spin-btn" onclick="toggleSpin()">Toggle Spin Animation</button>
                <div id="details" class="meta-info">No structure selected.</div>
            </div>
        </div>

        <script>
            let viewer = null;
            let isSpinning = false;

            window.addEventListener("DOMContentLoaded", function () {
                let element = document.getElementById("viewer");
                viewer = $3Dmol.createViewer(element, { backgroundColor: "0x0b0f19" });
                searchMOFs();
            });

            async function searchMOFs() {
                const sa = document.getElementById('min_sa').value || 0;
                const co2 = document.getElementById('min_co2').value || 0;
                const res = await fetch(`/search?min_surface_area=${sa}&min_co2_uptake=${co2}&limit=50`);
                const data = await res.json();
                
                document.getElementById('resultCount').innerText = `(${data.count} matches found)`;
                const tbody = document.querySelector('#resultsTable tbody');
                tbody.innerHTML = '';
                
                data.results.forEach(row => {
                    const tr = document.createElement('tr');
                    tr.onclick = () => loadMOF(row.mof_id, row);
                    tr.innerHTML = `<td><b>${row.mof_id}</b></td><td>${row.formula}</td><td>${row.surface_area_m2g?.toFixed(1) || 'N/A'}</td><td>${row.co2_uptake_2p5bar?.toFixed(1) || 'N/A'}</td>`;
                    tbody.appendChild(tr);
                });
            }

            async function loadMOF(mofId, row) {
                document.getElementById('selectedTitle').innerText = "Loading: " + mofId;
                document.getElementById('details').innerHTML = `<b>MOF ID:</b> ${row.mof_id}<br><b>Formula:</b> ${row.formula}<br><b>Surface Area:</b> ${row.surface_area_m2g?.toFixed(1) || 'N/A'} m²/g<br><b>CO₂ Uptake (2.5 bar):</b> ${row.co2_uptake_2p5bar?.toFixed(1) || 'N/A'} cm³/g<br><b>Void Fraction:</b> ${row.void_fraction?.toFixed(3) || 'N/A'}`;
                
                const res = await fetch('/cif', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ mof_id: mofId })
                });

                if (!res.ok) {
                    alert("Structure coordinate file could not be retrieved from server.");
                    document.getElementById('selectedTitle').innerText = "Load Failed";
                    return;
                }
                const xyzText = await res.text();
                
                viewer.clear();
                try {
                    let m = viewer.addModel(xyzText, "xyz");
                    try { m.inferBonds(); } catch(e) {}
                    viewer.setStyle({}, { stick: { radius: 0.1 }, sphere: { scale: 0.2, color: 'spectrum' } });
                    viewer.zoomTo();
                    viewer.render();
                } catch (err) {
                    console.error("Rendering error:", err);
                    alert("Could not render crystal geometry.");
                }
                
                if (isSpinning) {
                    viewer.spin('y', 1);
                }
                document.getElementById('selectedTitle').innerText = "Active: " + mofId;
            }

            function toggleSpin() {
                if (isSpinning) {
                    viewer.spin(false);
                    isSpinning = false;
                } else {
                    viewer.spin('y', 1);
                    isSpinning = true;
                }
            }
        </script>
    </body>
    </html>
    """

@app.get("/search")
def search_mofs(min_surface_area: float = 0.0, min_co2_uptake: float = 0.0, limit: int = 50):
    filtered = df.fillna(0)
    filtered = filtered[(filtered['surface_area_m2g'] >= min_surface_area) & (filtered['co2_uptake_2p5bar'] >= min_co2_uptake)]
    limited = filtered.head(limit)
    return {
        "count": len(filtered),
        "results": limited[['mof_id', 'formula', 'surface_area_m2g', 'co2_uptake_2p5bar', 'void_fraction']].to_dict(orient="records")
    }

@app.post("/cif", response_class=PlainTextResponse)
def get_cif_file(req: CIFRequest):
    mof_id = req.mof_id
    cif_path = os.path.join(CIF_DIR, f"{mof_id}.cif")
    
    if not os.path.exists(cif_path):
        id_part = mof_id.split("id_")[-1].replace(")", "") if "id_" in mof_id else mof_id
        matches = glob.glob(os.path.join(CIF_DIR, f"*{id_part}*.cif"))
        if matches:
            cif_path = matches[0]
        else:
            raise HTTPException(status_code=404, detail="CIF file not found.")
    
    try:
        # Convert crystal structure to Cartesian XYZ format on the server via pymatgen
        structure = Structure.from_file(cif_path)
        return structure.to(fmt="xyz")
    except Exception:
        # Fallback coordinate extractor for corrupted/unstructured CIF files
        atoms = []
        try:
            with open(cif_path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 4 and parts[0].isalpha() and not parts[0].startswith('_'):
                        try:
                            x = float(parts[1].split('(')[0])
                            y = float(parts[2].split('(')[0])
                            z = float(parts[3].split('(')[0])
                            atoms.append(f"{parts[0]} {x:.4f} {y:.4f} {z:.4f}")
                        except ValueError:
                            continue
        except Exception:
            pass
        
        if len(atoms) > 0:
            return f"{len(atoms)}\nFallback Extracted Atoms\n" + "\n".join(atoms)
        
        raise HTTPException(status_code=500, detail="Could not parse crystal geometry.")

# === DENOTION v2.0: Inverse MOF Design & Synthesis Methodology Endpoint ===
import sys
from pathlib import Path
from typing import Optional
from pydantic import BaseModel

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

_CATALOG_CACHE = None

class RecommendRequest(BaseModel):
    min_co2: Optional[float] = None
    min_gsa: Optional[float] = None
    max_gsa: Optional[float] = None
    min_pld: Optional[float] = None
    max_pld: Optional[float] = None
    min_lcd: Optional[float] = None
    max_lcd: Optional[float] = None
    min_vf: Optional[float] = None
    max_vf: Optional[float] = None
    min_density: Optional[float] = 0.5
    metals: Optional[str] = None
    exclude_metals: Optional[str] = "Cd,Pb,U"
    require_fg: Optional[str] = None
    max_uncertainty: Optional[float] = None
    w_co2: float = 0.6
    w_gsa: float = 0.4
    top_k: int = 5

@app.post("/recommend")
def recommend_mofs(req: RecommendRequest):
    """Inverse-design endpoint: target requirements -> ranked MOFs + synthesis templates."""
    global _CATALOG_CACHE
    from recommend_mofs import load_catalog, search_candidates, recommend_synthesis
    import pandas as pd

    if _CATALOG_CACHE is None:
        _CATALOG_CACHE = load_catalog()

    hits = search_candidates(req, _CATALOG_CACHE)
    out = []
    for rank, (_, r) in enumerate(hits.iterrows(), 1):
        out.append({
            "rank": rank,
            "mof_id": r["mof_id"],
            "formula": r["formula"],
            "metals": r["metals_str"],
            "co2_uptake_2p5bar": round(float(r["co2_uptake_2p5bar"]), 2) if pd.notna(r["co2_uptake_2p5bar"]) else None,
            "surface_area_m2g": round(float(r["surface_area_m2g"]), 1) if pd.notna(r["surface_area_m2g"]) else None,
            "pld_A": round(float(r["pld"]), 2),
            "lcd_A": round(float(r["lcd"]), 2),
            "void_fraction": round(float(r["void_fraction"]), 3),
            "density_gcm3": round(float(r["density"]), 3),
            "desirability": float(r["desirability"]),
            "uncertainty_std": round(float(r["uncertainty_std"]), 2) if pd.notna(r["uncertainty_std"]) else None,
            "synthesis_template": recommend_synthesis(r["metals_list"], r),
        })
    return {"catalog_size": len(_CATALOG_CACHE), "returned": len(out), "recommendations": out}
