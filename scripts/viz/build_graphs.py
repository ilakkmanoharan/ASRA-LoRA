from __future__ import annotations

import json
import shutil
from pathlib import Path

from scripts.paths import ASRA_DATA
from scripts.viz.common import DOCS, REPORTS, page_shell

try:
    import networkx as nx
    from pyvis.network import Network
except ImportError:
    nx = None
    Network = None


def build(max_nodes: int = 80) -> tuple[Path, Path]:
    graph_path = next(ASRA_DATA.glob("arc_exploration/graphs/*.json"), None)
    if not graph_path or nx is None:
        body = "<p>Install networkx pyvis and ensure ASRA_REPO is set.</p>"
        iframe = ""
    else:
        data = json.loads(graph_path.read_text(encoding="utf-8"))
        G = nx.DiGraph()
        visit = data.get("visit_counts") or {}
        for edge in data.get("edges", [])[:max_nodes]:
            G.add_edge(edge["from"][:8], edge["to"][:8], title=edge.get("action", ""), weight=edge.get("count", 1))
        net = Network(height="500px", width="100%", directed=True, bgcolor="#ffffff", font_color="#111")
        net.from_nx(G)
        for node in net.nodes:
            vc = visit.get(node["id"], visit.get(node.get("id"), 0))
            if isinstance(vc, dict):
                vc = vc.get("count", 1)
            node["value"] = max(1, int(vc) if vc else 1)
            node["color"] = "#5eead4" if node.get("value", 1) > 2 else "#818cf8"
        raw = DOCS / "assets" / "state_graph_raw.html"
        raw.parent.mkdir(parents=True, exist_ok=True)
        net.save_graph(str(raw))
        iframe = '<iframe class="graph-frame" src="assets/state_graph_raw.html"></iframe>'
        body = f"<p>State transition graph from <code>{graph_path.name}</code> — nodes are state hashes (prefix), edges are actions.</p>{iframe}"
    out = DOCS / "state-graph.html"
    out.write_text(page_shell("State Graph", "Tier 3 — transition graph from ASRA Phase 1 logs.", body, "state"), encoding="utf-8")
    return out, DOCS / "assets" / "state_graph_raw.html"


def build_exploration(max_edges: int = 120) -> Path:
    graph_path = next(ASRA_DATA.glob("arc_exploration/graphs/*.json"), None)
    if not graph_path or nx is None:
        body = "<p>Exploration graph unavailable.</p>"
    else:
        data = json.loads(graph_path.read_text(encoding="utf-8"))
        G = nx.DiGraph()
        for edge in data.get("edges", [])[:max_edges]:
            u, v = edge["from"][:8], edge["to"][:8]
            usefulness = float(edge.get("usefulness_score") or 0)
            G.add_edge(u, v, title=f"{edge.get('action')} usefulness={usefulness:.2f}", weight=usefulness + 0.1)
        net = Network(height="500px", width="100%", directed=True)
        net.from_nx(G)
        for node in net.nodes:
            node["color"] = "#fbbf24"
        raw = DOCS / "assets" / "exploration_graph_raw.html"
        net.save_graph(str(raw))
        body = f"""
        <p>Phase 3 exploration graph — edge width/color encodes usefulness scores.</p>
        <iframe class="graph-frame" src="assets/exploration_graph_raw.html"></iframe>
        <table class="stat-table"><tr><th>Metric</th><th>Value</th></tr>
        <tr><td>Edges sampled</td><td>{min(max_edges, len(data.get('edges',[])))}</td></tr>
        <tr><td>Frontier nodes</td><td>{len(data.get('frontier_nodes') or [])}</td></tr>
        </table>
        """
    out = DOCS / "exploration-graph.html"
    out.write_text(page_shell("Exploration Graph", "Visit heatmap and usefulness-weighted frontiers.", body, "explore"), encoding="utf-8")
    return out
