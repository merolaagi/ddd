"""Splice junctions from Snaptron (free, no key, no download).

Snaptron (Johns Hopkins, Langmead lab) indexes every RNA-seq splice junction
seen across large public compilations, so ddd can ask "which junctions in this
gene are NOT in any annotation, yet show up in hundreds of real samples?"
without storing terabytes on the Mac.

Compilations (all GRCh38): gtexv2 (GTEx v8, ~19k samples across 50+ tissues),
tcgav2 (TCGA tumours), srav3h (~300k SRA human samples), encode1159.

Coordinates: start = first intronic base, end = last intronic base (1-based),
so the donor exon ends at start-1 and the acceptor exon begins at end+1.
"""
from __future__ import annotations

import time

import httpx

BASE = "https://snaptron.cs.jhu.edu"
COMPILATIONS = ("gtexv2", "tcgav2", "srav3h", "encode1159")
_HEADERS = {"User-Agent": "ddd-conjectures/1 (research; github.com/merolaagi/ddd)"}
_PAUSE = 0.35          # be polite to a free academic service


def _get(path: str, params) -> str:
    time.sleep(_PAUSE)
    r = httpx.get(f"{BASE}/{path}", params=params, headers=_HEADERS, timeout=90, follow_redirects=True)
    r.raise_for_status()
    return r.text


def _num(v, cast=float, default=0):
    try:
        return cast(v)
    except (TypeError, ValueError):
        return default


def _annot(v) -> bool:
    v = (v or "").strip()
    return bool(v) and v != "0"


def parse_junctions(tsv: str) -> list[dict]:
    """Parse Snaptron's junction TSV by header name (robust to column order)."""
    lines = [ln for ln in tsv.splitlines() if ln.strip()]
    if not lines:
        return []
    head = lines[0].split("\t")
    if "start" not in head or "end" not in head:
        return []
    idx = {h: i for i, h in enumerate(head)}

    def col(parts, name, default=""):
        i = idx.get(name)
        return parts[i] if i is not None and i < len(parts) else default

    out = []
    for ln in lines[1:]:
        p = ln.split("\t")
        samples = []
        for tok in col(p, "samples").split(","):
            if ":" in tok:
                sid, cov = tok.split(":", 1)
                if sid:
                    samples.append((sid, _num(cov, float, 0.0)))
        out.append({
            "snaptron_id": col(p, "snaptron_id"),
            "chrom": col(p, "chromosome"),
            "start": _num(col(p, "start"), int),
            "end": _num(col(p, "end"), int),
            "length": _num(col(p, "length"), int),
            "strand": col(p, "strand"),
            "annotated": _annot(col(p, "annotated")),
            "annotated_sources": col(p, "annotated"),
            "left_motif": col(p, "left_motif").upper(),
            "right_motif": col(p, "right_motif").upper(),
            "left_annotated": _annot(col(p, "left_annotated")),
            "right_annotated": _annot(col(p, "right_annotated")),
            "samples_count": _num(col(p, "samples_count"), int),
            "coverage_sum": _num(col(p, "coverage_sum")),
            "coverage_median": _num(col(p, "coverage_median")),
            "samples": samples,
        })
    return out


def junctions(region: str, compilation: str = "gtexv2", novel_only: bool = True,
              min_samples: int = 100) -> list[dict]:
    """Junctions in a gene symbol or 'chrN:start-end' region."""
    if compilation not in COMPILATIONS:
        raise ValueError(f"compilation must be one of {COMPILATIONS}")
    params = [("regions", region), ("rfilter", f"samples_count>:{int(min_samples)}")]
    if novel_only:
        params.append(("rfilter", "annotated:0"))
    return parse_junctions(_get(f"{compilation}/snaptron", params))


LAST_SAMPLE_HEADER: list = []   # set by parse_samples so a run can report the real column names


def _is_tissue_name(v: str) -> bool:
    """A tissue is a name ('Brain - Cortex'), never a number. Guards against
    silently picking a numeric id or coverage column and printing '6.5' as a tissue."""
    v = (v or "").strip()
    return bool(v) and any(ch.isalpha() for ch in v)


def parse_samples(tsv: str) -> dict:
    """{sample_id: tissue} from Snaptron sample metadata (GTEx SMTS/SMTSD, else best guess)."""
    global LAST_SAMPLE_HEADER
    lines = [ln for ln in tsv.splitlines() if ln.strip()]
    if not lines:
        return {}
    head = lines[0].lstrip("#").split("\t")
    LAST_SAMPLE_HEADER = head
    idx = {h: i for i, h in enumerate(head)}
    sid_col = next((c for c in ("rail_id", "sample_id", "id", "external_id") if c in idx), head[0])
    tis_col = next((c for c in ("SMTSD", "SMTS", "smtsd", "smts",
                                "gdc_cases.project.primary_site", "tissue", "body_site")
                    if c in idx), None)
    if tis_col is None:
        return {}
    out = {}
    i, j = idx[sid_col], idx[tis_col]
    for ln in lines[1:]:
        p = ln.split("\t")
        if i < len(p) and j < len(p) and _is_tissue_name(p[j]):
            out[p[i]] = p[j].strip()
    return out


def sample_tissues(sample_ids: list[str], compilation: str = "gtexv2") -> dict:
    out = {}
    ids = [s for s in dict.fromkeys(sample_ids) if s]
    for k in range(0, len(ids), 100):
        try:
            out.update(parse_samples(_get(f"{compilation}/samples", [("ids", ",".join(ids[k:k + 100]))])))
        except Exception:
            continue
    return out
