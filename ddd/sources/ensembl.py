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


def junction_status(exons: list[dict], start: int, end: int) -> dict:
    """Pure function over Ensembl exon features (testable offline)."""
    donors, acceptors = defaultdict(set), defaultdict(set)
    for e in exons:
        tx = e.get("Parent") or e.get("transcript_id")
        if not tx:
            continue
        if e.get("end") == start - 1:
            donors[tx].add(e.get("exon_id") or e.get("id"))
        if e.get("start") == end + 1:
            acceptors[tx].add(e.get("exon_id") or e.get("id"))
    both = sorted(set(donors) & set(acceptors))
    return {
        "known": bool(both),
        "transcripts": both[:10],
        "donor_known": bool(donors),
        "acceptor_known": bool(acceptors),
    }


def check_junction(chrom: str, start: int, end: int) -> dict:
    c = chrom[3:] if chrom.lower().startswith("chr") else chrom
    lo, hi = start - 1, end + 1
    if hi - lo > 4_900_000:   # Ensembl overlap limit is 5 Mb
        return {"known": None, "error": "intron too long for overlap query"}
    try:
        exons = _get(f"/overlap/region/human/{c}:{lo}-{hi}", {"feature": "exon"})
    except Exception as e:
        return {"known": None, "error": str(e)[:160]}
    st = junction_status(exons, start, end)
    st["release_checked"] = "current Ensembl"
    return st


def gene(symbol: str) -> dict:
    try:
        g = _get(f"/lookup/symbol/homo_sapiens/{symbol}")
        return {"id": g.get("id"), "biotype": g.get("biotype"), "description": g.get("description"),
                "chrom": g.get("seq_region_name"), "start": g.get("start"), "end": g.get("end"),
                "strand": g.get("strand")}
    except Exception as e:
        return {"error": str(e)[:160]}
