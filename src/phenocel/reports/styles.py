"""Embedded, print-friendly, zero-CDN CSS for PhenoCel v0.2 HTML reports."""

from __future__ import annotations

from typing import Final

REPORT_CSS: Final[str] = (
    ":root{--bg:#f8fafc;--card:#fff;--ink:#0f172a;--muted:#475569;--b:#cbd5e1;--a:#1d4ed8;"
    "--ab:#eff6ff;--ok:#15803d;--okb:#f0fdf4;--w:#b45309;--wb:#fffbeb;--d:#b91c1c;--db:#fef2f2}"
    "*{box-sizing:border-box}body{margin:0;padding:1.2rem;background:var(--bg);color:var(--ink);"
    "font:14px/1.5 -apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif}.wrap{"
    "max-width:1200px;margin:0 auto}.ruo{background:var(--wb);border:1px solid #f59e0b;"
    "border-left:4px solid var(--w);color:#78350f;padding:.7rem 1rem;border-radius:6px;"
    "margin-bottom:1rem;font-size:.9rem}header.hero,section.card{background:var(--card);"
    "border:1px solid var(--b);border-radius:8px;padding:1rem 1.2rem;margin-bottom:1rem}"
    "h1{margin:0 0 .35rem;font-size:1.45rem}h2{margin:0 0 .6rem;font-size:1.1rem;"
    "border-bottom:1px solid var(--b);padding-bottom:.3rem}h3{margin:.55rem 0 .3rem}"
    ".meta{color:var(--muted);font-size:.87rem;margin:.2rem 0 .45rem}.badges,.pills{display:flex;"
    "flex-wrap:wrap;gap:.35rem;margin:.4rem 0}.badge{display:inline-block;padding:.15rem .5rem;"
    "border-radius:999px;font-size:.78rem;font-weight:600;background:#f1f5f9;"
    "border:1px solid var(--b)}.b-ok{background:var(--okb);color:var(--ok);border-color:#86efac}"
    ".b-info{background:var(--ab);color:var(--a);border-color:#93c5fd}.b-warn{background:var(--wb);"
    "color:var(--w);border-color:#fcd34d}.b-danger{background:var(--db);color:var(--d);"
    "border-color:#fca5a5}.b-nm{background:#e2e8f0;color:#334155;border-color:#94a3b8;"
    "font-style:italic}.banner{padding:.75rem 1rem;border-radius:6px;border:1px solid var(--b);"
    "margin-bottom:1rem}.banner-high{background:var(--okb);border-color:#86efac}.banner-moderate{"
    "background:var(--ab);border-color:#93c5fd}.banner-low{background:var(--wb);"
    "border-color:#fcd34d}.banner-abstain{background:var(--db);border-color:#fca5a5;"
    "border-left:4px solid var(--d)}.notice{background:var(--ab);border-left:4px solid var(--a);"
    "padding:.6rem .9rem;border-radius:4px}.tbl-wrap{overflow-x:auto}table{width:100%;"
    "border-collapse:collapse;font-size:.85rem}th,td{padding:.45rem .55rem;border-bottom:1px solid "
    "var(--b);text-align:left}th{background:#f1f5f9;font-weight:600;white-space:nowrap}.num{"
    "text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}.pill{font-family:"
    "ui-monospace,Consolas,monospace;font-size:.78rem;padding:.1rem .45rem;border-radius:4px;"
    "background:#f1f5f9;border:1px solid var(--b)}.pill-up{background:#fee2e2;border-color:#fca5a5;"
    "color:#991b1b}.pill-dn{background:#dbeafe;border-color:#93c5fd;color:#1e40af}a{color:var(--a);"
    "text-decoration:none}a:hover{text-decoration:underline}.kv{display:grid;grid-template-columns:"
    "repeat(auto-fit,minmax(220px,1fr));gap:.4rem .9rem;font-size:.86rem}.kv dt{color:var(--muted);"
    "font-size:.78rem;text-transform:uppercase}.kv dd{margin:0 0 .35rem;font-weight:500;"
    "word-break:break-word}.chart-svg{width:100%;max-width:720px;height:auto;display:block}"
    "@media print{body{background:#fff;padding:0;font-size:11px}header.hero,section.card{"
    "break-inside:avoid;border-color:#94a3b8}}"
)
__all__ = ["REPORT_CSS"]
