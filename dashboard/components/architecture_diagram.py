"""System architecture diagram for the home page."""

from __future__ import annotations

import base64
import html

import streamlit.components.v1 as components


def _architecture_svg() -> str:
    return """
<svg viewBox="0 0 920 340" xmlns="http://www.w3.org/2000/svg" role="img"
     aria-label="System architecture diagram">
  <defs>
    <linearGradient id="boxGrad" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#eff6ff"/>
      <stop offset="100%" stop-color="#dbeafe"/>
    </linearGradient>
    <linearGradient id="accentGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#2563eb"/>
      <stop offset="100%" stop-color="#1d4ed8"/>
    </linearGradient>
    <marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="3"
            orient="auto" markerUnits="strokeWidth">
      <path d="M0,0 L0,6 L7,3 z" fill="#64748b"/>
    </marker>
  </defs>

  <rect x="0" y="0" width="920" height="340" rx="18" fill="#f8fafc" stroke="#e2e8f0"/>

  <g font-family="Inter, Segoe UI, sans-serif">
    <rect x="24" y="42" width="118" height="58" rx="12" fill="url(#boxGrad)" stroke="#93c5fd"/>
    <text x="83" y="68" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">CIFAR-10</text>
    <text x="83" y="86" text-anchor="middle" font-size="10" fill="#64748b">Input Data</text>

    <line x1="142" y1="71" x2="168" y2="71" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>

    <rect x="168" y="42" width="132" height="58" rx="12" fill="url(#boxGrad)" stroke="#93c5fd"/>
    <text x="234" y="68" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">ResNet18</text>
    <text x="234" y="86" text-anchor="middle" font-size="10" fill="#64748b">Natural Training</text>

    <line x1="300" y1="71" x2="326" y2="71" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>

    <rect x="326" y="42" width="132" height="58" rx="12" fill="#fff7ed" stroke="#fdba74"/>
    <text x="392" y="68" text-anchor="middle" font-size="13" font-weight="700" fill="#9a3412">FGSM / PGD</text>
    <text x="392" y="86" text-anchor="middle" font-size="10" fill="#c2410c">Attack Generation</text>

    <line x1="458" y1="71" x2="484" y2="71" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>

    <rect x="484" y="42" width="132" height="58" rx="12" fill="#f0fdf4" stroke="#86efac"/>
    <text x="550" y="68" text-anchor="middle" font-size="13" font-weight="700" fill="#166534">Detection</text>
    <text x="550" y="86" text-anchor="middle" font-size="10" fill="#15803d">Mahalanobis Score</text>

    <line x1="616" y1="71" x2="642" y2="71" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>

    <rect x="642" y="42" width="132" height="58" rx="12" fill="url(#accentGrad)" stroke="#1d4ed8"/>
    <text x="708" y="68" text-anchor="middle" font-size="13" font-weight="700" fill="#ffffff">TRADES</text>
    <text x="708" y="86" text-anchor="middle" font-size="10" fill="#dbeafe">Fixed &#946; / Adaptive &#946;</text>

    <line x1="774" y1="71" x2="800" y2="71" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>

    <rect x="800" y="42" width="96" height="58" rx="12" fill="#eef2ff" stroke="#818cf8"/>
    <text x="848" y="68" text-anchor="middle" font-size="13" font-weight="700" fill="#312e81">Eval</text>
    <text x="848" y="86" text-anchor="middle" font-size="10" fill="#4338ca">Clean &#183; FGSM &#183; PGD</text>
  </g>

  <g font-family="Inter, Segoe UI, sans-serif">
    <line x1="708" y1="100" x2="708" y2="128" stroke="#64748b" stroke-width="2"/>
    <line x1="560" y1="128" x2="856" y2="128" stroke="#64748b" stroke-width="2"/>
    <line x1="560" y1="128" x2="560" y2="148" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>
    <line x1="708" y1="128" x2="708" y2="148" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>
    <line x1="856" y1="128" x2="856" y2="148" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>

    <rect x="490" y="148" width="140" height="52" rx="10" fill="#ffffff" stroke="#cbd5e1"/>
    <text x="560" y="172" text-anchor="middle" font-size="12" font-weight="600" fill="#0f172a">Fixed &#946; TRADES</text>
    <text x="560" y="188" text-anchor="middle" font-size="10" fill="#64748b">&#946; = 1, 6, 10</text>

    <rect x="638" y="148" width="140" height="52" rx="10" fill="#ffffff" stroke="#cbd5e1"/>
    <text x="708" y="172" text-anchor="middle" font-size="12" font-weight="600" fill="#0f172a">Adaptive &#946;</text>
    <text x="708" y="188" text-anchor="middle" font-size="10" fill="#64748b">CE-AP&#946; Controller</text>

    <rect x="786" y="148" width="140" height="52" rx="10" fill="#ffffff" stroke="#cbd5e1"/>
    <text x="856" y="172" text-anchor="middle" font-size="12" font-weight="600" fill="#0f172a">Robustness Eval</text>
    <text x="856" y="188" text-anchor="middle" font-size="10" fill="#64748b">PGD-20&#215;5 &#183; Full Test</text>
  </g>

  <g font-family="Inter, Segoe UI, sans-serif">
    <line x1="708" y1="200" x2="708" y2="228" stroke="#64748b" stroke-width="2" marker-end="url(#arrow)"/>
    <rect x="580" y="228" width="256" height="72" rx="14" fill="#0f172a" stroke="#1e293b"/>
    <text x="708" y="256" text-anchor="middle" font-size="14" font-weight="700" fill="#ffffff">Streamlit Dashboard</text>
    <text x="708" y="276" text-anchor="middle" font-size="10" fill="#94a3b8">Inference &#183; Attack Simulator &#183; Metrics &#183; History</text>
  </g>
</svg>
""".strip()


def render_system_architecture_diagram() -> None:
    """Render the pipeline diagram via a base64 SVG image inside an HTML component."""
    svg = _architecture_svg()
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    alt = html.escape("System architecture diagram")

    components.html(
        f"""
        <div style="
            width:100%;
            background:#ffffff;
            border:1px solid #e2e8f0;
            border-radius:16px;
            padding:8px;
            box-shadow:0 8px 24px rgba(15,23,42,0.05);
        ">
          <img
            src="data:image/svg+xml;base64,{encoded}"
            alt="{alt}"
            style="width:100%;height:auto;display:block;"
          />
        </div>
        """,
        height=400,
        scrolling=False,
    )
