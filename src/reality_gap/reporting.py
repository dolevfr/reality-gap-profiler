from __future__ import annotations

import json
from pathlib import Path
import shutil

from jinja2 import Template
import pandas as pd

from .analysis import AnalysisResult


TEMPLATE = Template("""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Reality Gap Profiler</title><style>
:root{--bg:#081018;--panel:#111d28;--muted:#91a5b7;--text:#eef5fb;--blue:#2c8cff;--green:#31cf89;--orange:#ff805a}
*{box-sizing:border-box}body{margin:0;background:linear-gradient(145deg,#081018,#101d29);color:var(--text);font:15px/1.5 system-ui,sans-serif}
main{max-width:1180px;margin:auto;padding:48px 24px}.eyebrow{color:#65aaff;letter-spacing:.13em;text-transform:uppercase;font-weight:700}
h1{font-size:44px;line-height:1.08;margin:8px 0 12px}h2{margin-top:42px}.lead{font-size:19px;color:#bdd0df;max-width:780px}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:28px 0}.card,.panel{background:rgba(17,29,40,.92);border:1px solid #25394a;border-radius:14px;padding:20px}.metric{font-size:32px;font-weight:750}.label{color:var(--muted)}
.plots{display:grid;grid-template-columns:1fr 1fr;gap:18px}.plots .wide{grid-column:1/-1}.plots img{width:100%;border-radius:9px;background:white}
.videos{display:grid;grid-template-columns:1fr 1fr;gap:18px}video{width:100%;border-radius:9px;background:black}.tag{color:var(--muted);font-family:monospace}
ol{padding-left:22px}li{margin:9px 0}table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:9px;border-bottom:1px solid #294052}th{color:#a9c3d7}
footer{color:var(--muted);margin:45px 0}@media(max-width:800px){.cards,.plots,.videos{grid-template-columns:1fr}.plots .wide{grid-column:auto}}
</style></head><body><main>
<div class="eyebrow">Qualia interview project · MuJoCo benchmark</div><h1>Reality Gap Profiler</h1>
<p class="lead">A task-conditioned diagnostic that identifies which mismatches between simulation and a physical workcell are most likely to cause pick-and-place failures.</p>
<section class="cards"><div class="card"><div class="metric">{{ episodes }}</div><div class="label">episodes</div></div>
<div class="card"><div class="metric">{{ success_rate }}</div><div class="label">success rate</div></div>
<div class="card"><div class="metric">{{ top_gap }}</div><div class="label">highest-ranked gap</div></div>
<div class="card"><div class="metric">{{ auc }}</div><div class="label">held-out ROC AUC</div></div></section>
<h2>Observed rollouts</h2><div class="videos">{% for video in videos %}<div class="panel"><video controls preload="metadata" src="{{ video.path }}"></video><div class="tag">{{ video.label }}</div></div>{% endfor %}</div>
<h2>Diagnostics</h2><div class="plots"><div class="panel"><img src="{{ plots.importance }}"></div><div class="panel"><img src="{{ plots.failures }}"></div><div class="panel wide"><img src="{{ plots.heatmap }}"></div></div>
<h2>Minimum calibration checklist</h2><div class="panel"><ol>{% for item in recommendations %}<li>{{ item }}</li>{% endfor %}</ol></div>
<h2>Ranked parameters</h2><div class="panel"><table><thead><tr><th>Parameter</th><th>Importance</th><th>Bootstrap 5–95%</th></tr></thead><tbody>
{% for row in importance_rows %}<tr><td>{{ row.parameter }}</td><td>{{ "%.4f"|format(row.importance) }}</td><td>{{ "%.3f"|format(row.bootstrap_p05) }}–{{ "%.3f"|format(row.bootstrap_p95) }}</td></tr>{% endfor %}</tbody></table></div>
<footer>Generated from reproducible rollout seeds. Importance is predictive, not automatically causal; use targeted interventions before changing the real workcell.</footer>
</main></body></html>""")


def generate_report(frame: pd.DataFrame, analysis: AnalysisResult, output_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    report_assets = output_dir / "report_assets"
    report_assets.mkdir(parents=True, exist_ok=True)
    relative_plots: dict[str, str] = {}
    for name, source in analysis.plots.items():
        destination = report_assets / Path(source).name
        shutil.copy2(source, destination)
        relative_plots[name] = str(destination.relative_to(output_dir))
    videos = []
    for _, row in frame.dropna(subset=["video_path"]).iterrows():
        source = Path(str(row["video_path"]))
        if source.exists():
            destination = report_assets / source.name
            shutil.copy2(source, destination)
            videos.append({"path": str(destination.relative_to(output_dir)), "label": f"Episode {int(row['episode_id'])}: {row['failure_mode']}"})
    auc = "n/a" if analysis.roc_auc is None else f"{analysis.roc_auc:.2f}"
    html = TEMPLATE.render(
        episodes=len(frame),
        success_rate=f"{frame['success'].mean():.1%}",
        top_gap=analysis.importances.iloc[0]["parameter"].replace("_", " "),
        auc=auc,
        videos=videos,
        plots=relative_plots,
        recommendations=analysis.recommendations,
        importance_rows=analysis.importances.to_dict("records"),
    )
    report_path = output_dir / "report.html"
    report_path.write_text(html, encoding="utf-8")
    summary = {
        "episodes": len(frame),
        "success_rate": float(frame["success"].mean()),
        "top_gap": str(analysis.importances.iloc[0]["parameter"]),
        "balanced_accuracy": analysis.balanced_accuracy,
        "roc_auc": analysis.roc_auc,
        "failure_modes": {str(k): int(v) for k, v in frame["failure_mode"].value_counts().items()},
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return report_path

