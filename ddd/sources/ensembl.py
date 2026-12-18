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
