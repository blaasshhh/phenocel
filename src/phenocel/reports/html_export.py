"""Compact, self-contained HTML5 report generator for PhenoCel v0.2 (Zero-GPU, Zero-CDN)."""

from __future__ import annotations

import html
import math
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal
from urllib.parse import quote, unquote, urlsplit

from phenocel import schemas as sc
from phenocel.reports.styles import REPORT_CSS

STRINGDB_SPECIES_HUMAN: Final[int] = 9606
STRINGDB_MAX_GENES: Final[int] = 20
_ALLOWED_HOSTS: Final[frozenset[str]] = frozenset({
    "string-db.org", "platform.opentargets.org",
    "pubmed.ncbi.nlm.nih.gov", "europepmc.org", "doi.org",
})
_CTRL_WS_RE: Final[re.Pattern[str]] = re.compile(r"[\s\x00-\x1f\x7f]")
_MODE_LABELS: Final[dict[str, str]] = {
    "mode_a_phenocopy": "Mode A · Phenocopy / Similarity",
    "mode_b_reversal": "Mode B · Disease Signature Reversal",
    "mode_c_target_modulation": "Mode C · Target Modulation",
}

ReportPayload = (
    sc.ScreeningResponseV2 | sc.SimulationSummaryResponse | sc.ExplainMatchResponseV2
    | Sequence[sc.MatchResultV2] | sc.ScreeningResponse | sc.SimulationResponse
    | Sequence[sc.MatchResult]
)
ReportExplanation = sc.ExplainMatchResponseV2 | sc.ExplainMatchResponse | None


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _badge(text: str, cls: str = "") -> str:
    return f'<span class="{f"badge {cls}".strip()}">{_esc(text)}</span>'


def _fmt(val: float | None, spec: str = ".2f") -> str:
    return _badge("Not measured", "b-nm") if (
        val is None or not math.isfinite(val)
    ) else _esc(format(val, spec))


def _card(title: str, inner: str) -> str:
    return f'<section class="card"><h2>{_esc(title)}</h2>{inner}</section>'


def _table(headers: Sequence[str], rows: Sequence[str]) -> str:
    ths = "".join(f"<th>{_esc(h)}</th>" for h in headers)
    return (
        f'<div class="tbl-wrap"><table><thead><tr>{ths}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _safe_https_url(url: str | None) -> str | None:
    if not isinstance(url, str):
        return None
    cleaned = url.strip()
    if not cleaned or _CTRL_WS_RE.search(cleaned):
        return None
    p = urlsplit(cleaned)
    dec = unquote(p.path)
    if (p.scheme.lower() != "https" or p.username or p.password
            or (p.hostname or "").lower() not in _ALLOWED_HOSTS
            or ".." in dec.split("/") or ".." in p.path or "\\" in dec):
        return None
    return cleaned


def _link(url: str | None, label: str) -> str:
    safe = _safe_https_url(url)
    return (
        f'<a href="{_esc(safe)}" target="_blank" rel="noopener noreferrer">{_esc(label)}</a>'
        if safe is not None else _esc(label)
    )


def build_stringdb_url(
    genes: Sequence[str], *, species: int = STRINGDB_SPECIES_HUMAN,
    max_genes: int = STRINGDB_MAX_GENES, caller_identity: str = "phenocel",
) -> str | None:
    """Build a STRING-db network URL for normalized HGNC gene symbols."""
    if isinstance(species, bool) or not isinstance(species, int) or species < 1:
        raise ValueError(f"species must be an integer >= 1 (got {species!r})")
    if isinstance(max_genes, bool) or not isinstance(max_genes, int) or max_genes < 1:
        raise ValueError(f"max_genes must be an integer >= 1 (got {max_genes!r})")
    if isinstance(genes, (str, bytes, bytearray)):
        raise TypeError("genes must be a sequence of gene symbol strings, not str/bytes")
    norm: list[str] = []
    for raw in genes:
        if not isinstance(raw, str):
            raise TypeError(f"gene symbol must be a str (got {type(raw).__name__})")
        sym = raw.strip().upper()
        if sym and sym not in norm:
            norm.append(sym)
            if len(norm) >= max_genes:
                break
    if not norm:
        return None
    enc = "%0d".join(quote(s, safe="") for s in norm)
    raw_c = caller_identity.strip() if isinstance(caller_identity, str) else ""
    caller = quote(raw_c or "phenocel", safe="")
    return _safe_https_url(
        f"https://string-db.org/cgi/network?identifiers={enc}"
        f"&species={species}&caller_identity={caller}"
    )


def build_opentargets_url(
    query: str, *, kind: Literal["search", "target", "drug"] = "search",
) -> str | None:
    """Build a safe Open Targets Platform URL for search, target, or drug identifiers."""
    if not isinstance(query, str):
        raise TypeError(f"query must be a str (got {type(query).__name__})")
    if kind not in ("search", "target", "drug"):
        raise ValueError(f"kind must be 'search', 'target', or 'drug' (got {kind!r})")
    cleaned = query.strip()
    if not cleaned or ".." in cleaned or _CTRL_WS_RE.search(cleaned.replace(" ", "")):
        return None
    enc = quote(cleaned, safe="")
    path = f"/search?q={enc}" if kind == "search" else f"/{kind}/{enc}"
    return _safe_https_url(f"https://platform.opentargets.org{path}")


def _header_badges(prov: sc.ProvenanceBlockV2) -> str:
    ev_c = {"experimental_direct": "b-ok", "statistical_transfer_cpu": "b-info",
            "virtual_cell_gpu": "b-warn"}.get(prov.evidence_tier, "")
    lc = {"commercial_safe": "b-ok", "local_import_only": "b-info",
          "academic_nc": "b-warn"}.get(prov.license_tier, "")
    parts = [
        _badge(f"Evidence: {prov.evidence_tier}", ev_c),
        _badge(f"License: {prov.license_tier}", lc),
        _badge("Air-Gapped Offline" if prov.air_gapped else "External Enrichment Opt-In",
               "b-ok" if prov.air_gapped else "b-warn"),
    ]
    if prov.domain_status == "zero_shot_OOD":
        parts.append(_badge("zero_shot_OOD", "b-danger"))
    if prov.quantization != "n/a":
        parts.append(_badge(f"Quant: {prov.quantization}",
                            "b-warn" if prov.quantization in ("int8", "nf4") else "b-info"))
    return "".join(parts)


def _render_confidence(conf: sc.QueryConfidence) -> str:
    is_abs = conf.status == "abstain"
    lbl = "Abstain / Low Signal" if is_abs else f"Confidence: {conf.status.upper()}"
    pills = "".join(_badge(r, "b-danger" if is_abs else "b-warn") for r in conf.reasons)
    return (
        f'<div class="banner banner-{_esc(conf.status)}" role="status">'
        f"<strong>{_esc(lbl)}</strong> — {_esc(conf.advisory_note)}"
        f'{f"<div class=\"badges\">{pills}</div>" if pills else ""}</div>'
    )


def _render_viability(v: sc.ViabilityAssessment) -> tuple[str, str]:
    nm = _badge("Not measured", "b-nm")
    if v.viability_status == "not_measured":
        vh = nm
    else:
        sev = {"none": "b-ok", "moderate": "b-warn", "high": "b-danger"}.get(v.severity, "")
        sel = f" · sel {v.selectivity_index:.2f}" if v.selectivity_index is not None else ""
        vh = f"{_badge(v.experimental_source or 'exp', sev)} {_fmt(v.viability_score)}{_esc(sel)}"
    sz = (
        nm if v.szalai_acute_stress_z is None and v.szalai_prolif_arrest_z is None
        else f"stress {_fmt(v.szalai_acute_stress_z)} / prolif {_fmt(v.szalai_prolif_arrest_z)}"
    )
    return vh, sz


def _render_candidates(rows: Sequence[sc.MatchResultV2]) -> str:
    if not rows:
        return _card("Ranked Candidates", '<p class="meta">No candidates returned.</p>')
    nm, top = _badge("Not measured", "b-nm"), list(rows[:10])
    svg_p = [
        f'<svg class="chart-svg" role="img" aria-label="Top candidate tau scores" '
        f'viewBox="0 0 680 {28 * len(top) + 20}" xmlns="http://www.w3.org/2000/svg">'
    ]
    for i, r in enumerate(top):
        w, y = max(2.0, min(360.0, abs(r.tau_score) * 3.6)), 12 + i * 28
        short = r.name[:26] + ("…" if len(r.name) > 26 else "")
        svg_p.append(
            f'<text x="4" y="{y + 13}" font-size="11" fill="#0f172a">{_esc(short)}</text>'
            f'<rect x="210" y="{y}" width="{w:.1f}" height="18" rx="3" '
            f'fill="{"#1d4ed8" if r.tau_score >= 0 else "#0f766e"}"/>'
            f'<text x="{216 + w:.1f}" y="{y + 13}" font-size="11" fill="#334155">'
            f"{r.tau_score:+.1f}</text>"
        )
    body: list[str] = []
    for idx, r in enumerate(rows, 1):
        cl = f" {_badge(f'cluster ×{r.cluster_size}')}" if r.cluster_size > 1 else ""
        c = r.consensus
        cons = nm if (c is None or c.n_lines_measured == 0) else (
            f"<strong>{c.n_lines_supporting}/{c.n_lines_measured}</strong>"
            f'<div class="meta">{_esc(c.organ_scope)}</div>'
        )
        vh, sz = _render_viability(r.viability)
        t_links = [
            _link(
                build_opentargets_url(g, kind="search"),
                g + (f" ({', '.join(r.known_target_uniprot_ids[g][:2])})"
                     if r.known_target_uniprot_ids.get(g) else "")
                + (f" [{r.known_target_kinase_families[g]}]"
                   if r.known_target_kinase_families.get(g) not in (None, "non_kinase") else ""),
            ) for g in r.known_targets[:6]
        ]
        body.append(
            f'<tr><td class="num">{idx}</td><td><strong>{_esc(r.name)}</strong>{cl}'
            f'<div class="meta">{_esc(r.perturbation_id)} · {_esc(r.modality)}</div></td>'
            f'<td class="num"><strong>{r.tau_score:+.1f}</strong>'
            f'<div class="meta">FDR {_fmt(r.fdr_bh, ".3g")}</div></td>'
            f'<td>{cons}</td><td class="num">'
            f'{_esc(f"{r.dose_um:g} µM" if r.dose_um is not None else "—")}</td>'
            f"<td>{vh}</td><td>{sz}</td>"
            f'<td>{_esc(r.clinical_phase or "—")}<div class="meta">{_esc(r.moa or "")}</div></td>'
            f'<td>{", ".join(t_links) or "—"}</td></tr>'
        )
    cols = ("#", "Candidate", "τ / BH-FDR", "Consensus", "Dose", "Experimental Viability",
            "Decoupled Szalai", "Phase / MoA", "Targets (HGNC · UniProt)")
    return _card("Ranked Candidates", "".join(svg_p) + "</svg>" + _table(cols, body))


def _render_pathways(pathways: Sequence[sc.FunctionalPathwayResult]) -> str:
    if not pathways:
        return ""
    rows = [
        f"<tr><td><strong>{_esc(p.pathway_id)}</strong>"
        f'<div class="meta">{_esc(p.pathway_name)}</div></td>'
        f"<td>{_esc(p.collection)}</td><td>{_esc(p.method.upper())}</td>"
        f'<td class="num">{_fmt(p.score)}</td><td class="num">{_fmt(p.fdr_bh, ".3g")}</td>'
        f'<td class="num">{p.n_genes_measured}/{p.n_genes_total}</td><td>'
        + (
            _badge("Not measured", "b-nm") if p.status == "not_measured" or p.score is None
            else _badge("Activated" if p.score >= 0 else "Repressed",
                        "b-danger" if p.score >= 0 else "b-info")
        )
        + "</td></tr>"
        for p in pathways
    ]
    cols = ("Pathway", "Collection", "Method", "Score", "BH-FDR", "Genes Measured", "Direction")
    return _card("Offline Functional Pathways (ULM / WMean)", _table(cols, rows))


def _render_mode_c(summaries: Sequence[sc.TargetBasalSummaryV2]) -> str:
    if not summaries:
        return ""
    nm = _badge("Not measured", "b-nm")
    notice = summaries[0].mrna_vs_enzymatic_notice or sc.MRNA_VS_ENZYMATIC_NOTICE
    rows: list[str] = []
    for s in summaries:
        m = s.basal_status == "measured"
        rng = f"[{s.lfc_min:+.2f}, {s.lfc_max:+.2f}]" if (
            s.lfc_min is not None and s.lfc_max is not None
        ) else nm
        ldr = _badge("Low dynamic range", "b-warn") if s.low_dynamic_range_alert else (
            _badge("OK", "b-ok")
        )
        rows.append(
            f"<tr><td><strong>{_link(build_opentargets_url(s.gene), s.gene)}</strong></td>"
            f"<td>{_esc(s.uniprot_id or '—')}</td><td>{_esc(s.kinase_family)}</td>"
            f"<td>{_esc(s.desired_direction)}</td>"
            f"<td>{_badge('measured', 'b-ok') if m else _badge('not_measured', 'b-nm')}</td>"
            f'<td class="num">{_fmt(s.basal_mean_expr, ".3f") if m else nm}</td>'
            f'<td class="num">{rng}</td><td>{ldr}</td></tr>'
        )
    cols = ("Gene", "UniProt", "Kinase Family", "Direction", "Basal Status",
            "Basal Mean Expr", "Catalog LFC [min, max]", "Dynamic Range")
    return _card("Mode C Target Basal Summary",
                 f'<div class="notice">{_esc(notice)}</div>' + _table(cols, rows))


def _render_genes(
    up: Sequence[str], down: Sequence[str], agg_up: Sequence[str] = (),
    agg_down: Sequence[str] = (), heading: str = "Leading-Edge & Aggravated Genes",
    ot_query: str | None = None,
) -> str:
    all_g = list(dict.fromkeys([*up, *down, *agg_up, *agg_down]))
    if not all_g:
        return ""
    s_url, target = build_stringdb_url(all_g), ot_query or all_g[0]
    o_url = build_opentargets_url(target, kind="search")
    s_lbl = f"STRING-db Network ({min(len(all_g), STRINGDB_MAX_GENES)} genes)"
    links = " · ".join(x for x in (
        _link(s_url, s_lbl) if s_url else "",
        _link(o_url, f"Open Targets ({target})") if o_url else "",
    ) if x)
    secs = [
        f'<h3>{lbl} ({len(gs)})</h3><div class="pills">'
        + "".join(f'<span class="pill {cls}">{_esc(g)}</span>' for g in gs[:25]) + "</div>"
        for lbl, gs, cls in (("Matched Up", up, "pill-up"), ("Matched Down", down, "pill-dn"),
                             ("Aggravated", [*agg_up, *agg_down], "")) if gs
    ]
    return _card(heading, (f'<p class="meta">{links}</p>' if links else "") + "".join(secs))


def _render_provenance(prov: sc.ProvenanceBlockV2, privacy: str | None = None) -> str:
    items: list[tuple[str, str]] = [
        ("Pack", f"{prov.pack_id} ({prov.pack_version})"), ("Evidence Tier", prov.evidence_tier),
        ("License Tier", f"{prov.license_tier} ({prov.upstream_license})"),
        ("Cell Lines Scope", ", ".join(prov.cell_lines_scope) or "—"),
        ("Dose (µM)", f"{prov.dose_um:g}" if prov.dose_um is not None else "—"),
        ("Scoring Method", prov.scoring_method), ("Indication Context", prov.indication_context),
        ("Domain Status", prov.domain_status), ("Quantization", prov.quantization),
        ("Air-Gapped", "Yes (offline)" if prov.air_gapped else "No (external opt-in)"),
        ("Timestamp (UTC)", prov.timestamp_utc.strftime("%Y-%m-%d %H:%M:%S UTC")),
    ]
    if prov.predictor_id:
        items.insert(5, ("Predictor", prov.predictor_id))
    dl = "".join(f"<div><dt>{_esc(k)}</dt><dd>{_esc(v)}</dd></div>" for k, v in items)
    pw = f'<div class="ruo">{_esc(prov.precision_warning)}</div>' if prov.precision_warning else ""
    pv = f'<div class="notice">{_esc(privacy)}</div>' if privacy else ""
    return _card("Provenance", f'{pw}{pv}<dl class="kv">{dl}</dl>')


def _render_kv(label: str, data: Mapping[str, Any] | None) -> str:
    if not data:
        return ""
    rows = [
        f"<tr><th>{_esc(k)}</th><td>"
        f"{_link(v, v) if isinstance(v, str) and '://' in v else _esc(v)}</td></tr>"
        for k, v in list(data.items())[:12]
    ]
    return _card(label, f"<table><tbody>{''.join(rows)}</tbody></table>")


def _render_explain_v2(exp: sc.ExplainMatchResponseV2) -> str:
    return "".join([
        _render_genes(exp.leading_edge_up, exp.leading_edge_down, exp.aggravated_genes_up,
                      exp.aggravated_genes_down, f"Match Explanation · {exp.candidate.name}",
                      exp.candidate.name),
        _render_pathways(exp.functional_pathways), _render_mode_c(exp.target_basal_summaries),
        _render_kv("Compound Metadata", exp.compound_metadata),
        _render_kv("External Enrichment (Opt-In)", exp.enrichment_external),
        _render_kv("External Literature (Opt-In)", exp.literature_external),
    ])


def _adapt_v1_match(m: sc.MatchResult) -> sc.MatchResultV2:
    return sc.MatchResultV2(
        perturbation_id=m.perturbation_id, name=m.name, modality=m.modality,
        evidence_tier="virtual_cell_gpu", dose_um=m.concentration_um, tau_score=m.tau_score,
        raw_score=m.stage2_xsum if m.stage2_xsum is not None else (m.stage1_xsum or 0.0),
        promiscuity_score=m.promiscuity_score, target_specificity_score=m.target_specificity_score,
        moa=m.moa, clinical_phase=m.clinical_phase, known_targets=list(m.known_targets),
        n_genes_measured=len(m.matched_genes_up) + len(m.matched_genes_down),
        matched_genes_up=list(m.matched_genes_up), matched_genes_down=list(m.matched_genes_down),
        viability=sc.ViabilityAssessment(
            viability_status="not_measured", szalai_acute_stress_z=m.viability_stress_score,
            severity="not_measured", advisory_note=m.toxicity_alert.advisory_note,
        ),
    )


def _adapt_v1_prov(p: sc.ProvenanceBlock) -> sc.ProvenanceBlockV2:
    return sc.ProvenanceBlockV2(
        pack_id=p.index_version or p.context_id, pack_version="v0.1-compat",
        evidence_tier="virtual_cell_gpu", license_tier="commercial_safe",
        upstream_license="Apache-2.0 / Gemma Terms", dose_um=p.concentration_um,
        cell_lines_scope=[p.cell_lineage or p.context_id],
        predictor_id=f"{p.model_id}@{p.model_revision}", quantization=p.quantization,
        precision_warning=p.precision_warning, domain_status=p.domain_status,
        scoring_method=f"v0.1 ({p.decoder_name})", air_gapped=True,
        timestamp_utc=p.timestamp_utc, research_use_only_notice=p.research_use_only_notice,
    )


def _top_genes(rows: Sequence[sc.MatchResultV2]) -> str:
    t = rows[:3]
    return _render_genes(
        [g for r in t for g in r.matched_genes_up], [g for r in t for g in r.matched_genes_down],
        [g for r in t for g in r.aggravated_genes_up],
        [g for r in t for g in r.aggravated_genes_down],
    )


def build_html_report(
    payload: ReportPayload, *, title: str = "PhenoCel Screening Report",
    explanation: ReportExplanation = None,
) -> str:
    """Render a standalone, offline-safe, XSS-hardened HTML5 report string."""
    if not isinstance(title, str) or not title.strip():
        raise ValueError("title must be a non-empty string")
    if explanation is not None and not isinstance(
        explanation, (sc.ExplainMatchResponseV2, sc.ExplainMatchResponse)
    ):
        raise TypeError(f"Unsupported explanation type: {type(explanation).__name__}")
    clean_title, gen_utc = title.strip(), datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    privacy: str | None = None
    extra = ""
    if isinstance(explanation, sc.ExplainMatchResponseV2):
        extra, privacy = _render_explain_v2(explanation), explanation.third_party_privacy_notice
    elif isinstance(explanation, sc.ExplainMatchResponse):
        extra = _render_genes(
            explanation.leading_edge_up, explanation.leading_edge_down,
            explanation.aggravated_genes_up, explanation.aggravated_genes_down,
            f"Match Explanation · {explanation.candidate.name}", explanation.candidate.name,
        ) + _render_kv("External Enrichment", explanation.enrichment) + _render_kv(
            "External Literature", explanation.literature
        )
        privacy = explanation.third_party_privacy_notice

    def _warns(ws: Sequence[str]) -> str:
        return _card("Warnings", f"<ul>{''.join(f'<li>{_esc(w)}</li>' for w in ws)}</ul>") if ws \
            else ""

    if isinstance(payload, sc.ScreeningResponseV2):
        prov, ruo = payload.provenance, payload.research_use_only_notice
        sub = f"{_MODE_LABELS.get(payload.mode, payload.mode)} · {payload.query_summary}"
        cov = f"{payload.query_coverage * 100:.1f}%" if payload.query_coverage is not None \
            else "Not measured"
        parts = [
            _render_confidence(payload.confidence),
            f'<p class="meta">Genes measured: {payload.n_genes_measured}/{payload.n_genes_input}'
            f" ({_esc(cov)})</p>",
            _render_candidates(payload.results), _render_pathways(payload.functional_pathways),
            _render_mode_c(payload.target_basal_summaries), _top_genes(payload.results),
            extra, _warns(payload.warnings),
        ]
    elif isinstance(payload, sc.SimulationSummaryResponse):
        prov, ruo = payload.provenance, payload.research_use_only_notice
        sp, ah = payload.spec, payload.artifact_handle
        lbl = sp.drug_name or sp.gene_symbol or sp.treatment_name or sp.modality
        sub, (vh, sz) = f"Forward Simulation · {lbl}", _render_viability(payload.viability)
        sim_kv = "".join(f"<div><dt>{_esc(k)}</dt><dd>{v}</dd></div>" for k, v in (
            ("Perturbation", f"{_esc(lbl)} ({_esc(sp.modality)})"),
            ("Pack / Cell", f"{_esc(sp.pack_id)} / {_esc(sp.cell_line or sp.decoder_name or '—')}"),
            ("Artifact", f"{_esc(ah.artifact_id)} ({ah.n_genes_measured} genes)"),
            ("Viability / Szalai", f"{vh} · {sz}"),
            ("Cache", f"{payload.cache_hits} hits / {payload.cache_misses} misses"),
        ))
        sec = _render_candidates(payload.search_summary.results) if payload.search_summary else ""
        parts = [
            _render_confidence(payload.confidence),
            _card("Simulation Summary", f'<dl class="kv">{sim_kv}</dl>'),
            _render_genes(ah.top_up, ah.top_down, heading="Top Predicted Genes", ot_query=lbl),
            sec, extra, _warns(payload.warnings),
        ]
    elif isinstance(payload, sc.ExplainMatchResponseV2):
        prov, ruo = payload.provenance, payload.research_use_only_notice
        sub = f"{_MODE_LABELS.get(payload.mode, payload.mode)} · {payload.query_label}"
        privacy = payload.third_party_privacy_notice or privacy
        parts = [_render_confidence(payload.confidence), _render_candidates([payload.candidate]),
                 _render_explain_v2(payload)]
    elif isinstance(payload, sc.ScreeningResponse):
        prov, ruo = _adapt_v1_prov(payload.provenance), payload.research_use_only_notice
        sub = f"{_MODE_LABELS.get(payload.mode, payload.mode)} · {payload.query_summary}"
        rows = [_adapt_v1_match(r) for r in payload.results]
        basal_v2 = [
            sc.TargetBasalSummaryV2(
                gene=s.gene, desired_direction=s.desired_direction,
                basal_status="measured" if s.basal_mean_expr is not None else "not_measured",
                basal_mean_expr=s.basal_mean_expr, n_catalog_measured=s.n_catalog_rows_checked,
                basal_expressed_frac=s.basal_expressed_frac if s.basal_mean_expr is not None
                else None,
                lfc_min=s.lfc_min if s.n_catalog_rows_checked > 0 else None,
                lfc_max=s.lfc_max if s.n_catalog_rows_checked > 0 else None,
                low_dynamic_range_alert=bool(s.warning),
            ) for s in payload.target_basal_summaries
        ]
        parts = [_render_candidates(rows), _render_mode_c(basal_v2), _top_genes(rows),
                 extra, _warns(payload.warnings)]
    elif isinstance(payload, sc.SimulationResponse):
        pred = payload.prediction
        prov, ruo, ps = _adapt_v1_prov(pred.provenance), payload.research_use_only_notice, pred.spec
        lbl = ps.drug_name or ps.gene_symbol or ps.treatment_name or ps.modality
        sub = f"Forward Simulation (v0.1 compat) · {lbl}"
        sec = (_render_candidates([_adapt_v1_match(r) for r in payload.search_results.results])
               if payload.search_results else "")
        parts = [_render_genes(pred.stage1_up, pred.stage1_down, heading="Predicted Stage 1 Genes",
                               ot_query=lbl), sec, extra, _warns(payload.warnings)]
    elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes, bytearray)):
        items = list(payload)
        if all(isinstance(x, sc.MatchResultV2) for x in items):
            rows, is_v1 = [x for x in items if isinstance(x, sc.MatchResultV2)], False
        elif all(isinstance(x, sc.MatchResult) for x in items):
            rows = [_adapt_v1_match(x) for x in items if isinstance(x, sc.MatchResult)]
            is_v1 = bool(items)
        else:
            raise TypeError("Sequence payload must contain only MatchResultV2 or MatchResult items")
        pred_id = "adhoc" if (rows and rows[0].evidence_tier == "virtual_cell_gpu") else None
        prov = (
            _adapt_v1_prov(items[0].provenance) if is_v1 and isinstance(items[0], sc.MatchResult)
            else sc.ProvenanceBlockV2(
                pack_id="adhoc_candidates", pack_version="v0.2",
                evidence_tier=rows[0].evidence_tier if rows else "experimental_direct",
                license_tier="commercial_safe", upstream_license="Apache-2.0",
                predictor_id=pred_id, scoring_method="candidate_sequence",
            )
        )
        ruo = sc.RESEARCH_USE_ONLY_NOTICE if is_v1 else sc.RESEARCH_USE_ONLY_NOTICE_V2
        sub = f"Candidate List · {len(rows)} candidates"
        parts = [_render_candidates(rows), _top_genes(rows), extra]
    else:
        raise TypeError(f"Unsupported report payload type: {type(payload).__name__}")
    ext_exp = isinstance(explanation, sc.ExplainMatchResponseV2) and not (
        explanation.provenance.air_gapped
    )
    hdr_prov = prov.model_copy(update={"air_gapped": False}) if ext_exp else prov
    body = "".join([*parts, _render_provenance(hdr_prov, privacy)])
    return (
        '<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        f"<title>{_esc(clean_title)}</title>\n<style>\n{REPORT_CSS}\n</style>\n</head>\n<body>\n"
        f'<div class="wrap">\n<div class="ruo" role="note"><strong>Research-Use-Only:</strong> '
        f'{_esc(ruo)}</div>\n<header class="hero">\n<h1>{_esc(clean_title)}</h1>\n'
        f'<p class="meta">{_esc(sub)} · Generated {_esc(gen_utc)}</p>\n'
        f'<div class="badges">{_header_badges(hdr_prov)}</div>\n</header>\n'
        f"{body}\n</div>\n</body>\n</html>\n"
    ).replace("\r\n", "\n").replace("\r", "\n")


def render_html_report(
    payload: ReportPayload, output_path: Path | str, *,
    title: str = "PhenoCel Screening Report", explanation: ReportExplanation = None,
) -> Path:
    """Write a self-contained HTML5 report to ``output_path`` (UTF-8, strict LF)."""
    if not isinstance(output_path, (Path, str)) or not str(output_path).strip():
        raise ValueError("output_path must be a non-empty filesystem path")
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(build_html_report(payload, title=title, explanation=explanation))
    return target


__all__ = [
    "STRINGDB_MAX_GENES", "STRINGDB_SPECIES_HUMAN",
    "build_html_report", "build_opentargets_url", "build_stringdb_url", "render_html_report",
]
