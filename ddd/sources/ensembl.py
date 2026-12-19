"""Ensembl REST (free, no key): is a splice junction already in today's annotation?

Snaptron's 'annotated' flag reflects the annotation sets it was built with, which
are older than current GENCODE/Ensembl. This is the second, up-to-date check:
a junction is known if some current transcript has an exon ending exactly at the
donor (start-1) and another exon starting exactly at the acceptor (end+1).
"""
from __future__ import annotations

import time
from collections import defaultdict

import httpx

BASE = "https://rest.ensembl.org"
_H = {"Content-Type": "application/json", "Accept": "application/json"}


def _get(path, params=None):
    time.sleep(0.1)  # Ensembl asks for <=15 requests/s
    r = httpx.get(f"{BASE}{path}", params=params, headers=_H, timeout=60)
    if r.status_code == 429:
        time.sleep(float(r.headers.get("Retry-After", 2)))
        r = httpx.get(f"{BASE}{path}", params=params, headers=_H, timeout=60)
    r.raise_for_status()
    return r.json()


def sequence(chrom: str, start: int, end: int) -> str:
    """Plain genomic sequence for a region (GRCh38, forward strand). '' on failure."""
    c = chrom[3:] if str(chrom).lower().startswith("chr") else chrom
    if end < start or end - start > 10_000:
        return ""
    try:
        r = httpx.get(f"{BASE}/sequence/region/human/{c}:{start}..{end}",
                      params={"content-type": "text/plain"},
                      headers={"Accept": "text/plain"}, timeout=30)
        r.raise_for_status()
        return (r.text or "").strip()
    except Exception:
        return ""


def microhomology(chrom: str, start: int, end: int, k: int = 12) -> dict | None:
    """Direct repeat shared by the start of a removed segment and the sequence just
    after it.

    A polymerase or reverse transcriptase that slips between two identical short
    runs deletes everything between them, so a deletion flanked by microhomology is
    the expected artifact rather than a cut-and-reseal event. The longer the shared
    run, the more easily slippage explains the deletion without any enzyme.
    """
    a = sequence(chrom, start, start + k - 1)          # first bases of the removed segment
    b = sequence(chrom, end + 1, end + k)              # bases immediately after it
    if not a or not b:
        return None
    n = 0
    for x, y in zip(a.upper(), b.upper()):
        if x != y:
            break
        n += 1
    return {"length": n, "repeat": a[:n], "removed_starts": a, "resumes": b}


def paralog_offsets(symbol: str, max_paralogs: int = 20) -> list[dict]:
    """Distances from this gene to each of its same-chromosome paralogs.

    Why this matters: a read whose two halves align to two near-identical copies of
    a gene produces a spurious "junction" whose span equals the distance between
    the copies. So a junction whose length matches one of these offsets is the
    signature of paralog mismapping, not splicing. Observed at HSPA1A/HSPA1B,
    where junctions of 12,109-12,193 bp track the ~12.2 kb offset between them.
    """
    g = gene(symbol)
    if not g or g.get("error") or not g.get("start"):
        return []
    chrom, s, e = g.get("chrom"), g.get("start"), g.get("end")
    try:
        hs = _get(f"/homology/symbol/human/{symbol}",
                  {"type": "paralogues", "format": "condensed", "target_species": "human"})
    except Exception:
        return []
    ids = []
    for d in (hs.get("data") or []):
        for h in (d.get("homologies") or []):
            tid = (h.get("target") or {}).get("id")
            if tid and tid != g.get("id"):
                ids.append(tid)
    out, seen = [], set()
    for pid in ids[:max_paralogs]:
        if pid in seen:
            continue
        seen.add(pid)
        try:
            p = _get(f"/lookup/id/{pid}")
        except Exception:
            continue
        if p.get("seq_region_name") != chrom:
            continue          # a paralog on another chromosome cannot fake an intra-chrom junction
        name = p.get("display_name") or pid
        for a, b in ((s, p.get("start")), (e, p.get("end"))):
            if a and b and a != b:
                out.append({"paralog": name, "offset": abs(b - a)})
    return out


DEFAULT_OFFSETS = (-1, 1)   # documented Snaptron convention: exon ends at start-1, next starts at end+1


def junction_status(exons: list[dict], start: int, end: int, offsets=DEFAULT_OFFSETS) -> dict:
    """Pure function over Ensembl exon features (testable offline).

    `offsets` is (donor_off, acceptor_off): a transcript knows this junction when
    one of its exons ends at start+donor_off and another starts at end+acceptor_off.
    The pair is calibrated per run rather than assumed — see calibrate().
    """
    d_off, a_off = offsets
    donors, acceptors = defaultdict(set), defaultdict(set)
    for e in exons:
        tx = e.get("Parent") or e.get("transcript_id")
        if not tx:
            continue
        if e.get("end") == start + d_off:
            donors[tx].add(e.get("exon_id") or e.get("id"))
        if e.get("start") == end + a_off:
            acceptors[tx].add(e.get("exon_id") or e.get("id"))
    both = sorted(set(donors) & set(acceptors))
    return {
        "known": bool(both),
        "transcripts": both[:10],
        "donor_known": bool(donors),
        "acceptor_known": bool(acceptors),
    }


def exons_around(chrom: str, start: int, end: int) -> list[dict]:
    """Exons overlapping the intron, widened by 2 bp so any ±1 convention is covered."""
    c = chrom[3:] if chrom.lower().startswith("chr") else chrom
    lo, hi = start - 2, end + 2
    if hi - lo > 4_900_000:   # Ensembl overlap limit is 5 Mb
        raise ValueError("intron too long for overlap query")
    return _get(f"/overlap/region/human/{c}:{lo}-{hi}", {"feature": "exon"})


def calibrate(controls: list[tuple]) -> dict:
    """Work out which coordinate convention this junction source uses, using
    junctions that are KNOWN to be annotated as positive controls.

    controls: [(chrom, start, end), ...] already-annotated junctions.
    Returns the offset pair that explains the most controls, plus whether the
    check can be trusted at all. If no pair recognises a known junction, the
    Ensembl lookup is broken and the caller must not treat 'not known' as novel.
    """
    cache = []
    for chrom, s, e in controls:
        try:
            cache.append((exons_around(chrom, s, e), s, e))
        except Exception:
            continue
    best, best_n = None, -1
    for d in (-1, 0, 1):
        for a in (-1, 0, 1):
            n = sum(1 for ex, s, e in cache if junction_status(ex, s, e, (d, a))["known"])
            if n > best_n or (n == best_n and (d, a) == DEFAULT_OFFSETS):
                best, best_n = (d, a), n
    tested = len(cache)
    # trust it only if it recognises a clear majority of known junctions
    ok = tested >= 2 and best_n >= max(2, (tested + 1) // 2)
    return {"offsets": best or DEFAULT_OFFSETS, "matched": best_n, "tested": tested, "ok": ok}


def check_junction(chrom: str, start: int, end: int, offsets=DEFAULT_OFFSETS) -> dict:
    try:
        exons = exons_around(chrom, start, end)
    except Exception as e:
        return {"known": None, "error": str(e)[:160]}
    st = junction_status(exons, start, end, offsets)
    st["release_checked"] = "current Ensembl"
    st["offsets"] = list(offsets)
    return st


def gene(symbol: str) -> dict:
    try:
        g = _get(f"/lookup/symbol/homo_sapiens/{symbol}")
        return {"id": g.get("id"), "biotype": g.get("biotype"), "description": g.get("description"),
                "chrom": g.get("seq_region_name"), "start": g.get("start"), "end": g.get("end"),
                "strand": g.get("strand")}
    except Exception as e:
        return {"error": str(e)[:160]}
