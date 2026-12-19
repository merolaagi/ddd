"""Conjecture Forge — the shared scaffolding every conjecture generator stands on.

The splice miner taught three lessons the hard way, and this module turns each
one into a standing rule that a generator cannot opt out of:

  1. A generator that cannot rediscover something already known is not
     measuring anything.  `run_controls` makes every generator prove itself on
     held-out truth before its novel output counts, and `Abort` stops the run
     when it fails.  (v0.46: a silent novelty check reported 32 of 32 junctions
     as novel.)

  2. A claim already in the literature is a lookup, not a conjecture.
     `prior_art` and `co_mention` put a real number on that, and candidates
     above the threshold are filed `known` rather than queued for review.

  3. Hub nodes make everything look connected to everything.  `hub_penalty`
     charges for intermediates that link to half the graph, so a path through
     "protein binding" never scores like a path through a specific complex.

Generators return Candidates; this module gates, scores and files them into the
same review queue the splice miner uses, so one skeptic pass covers them all.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from ..sources.literature import BASE, _get_json
from . import conjectures as cj


class Abort(RuntimeError):
    """A generator failed its positive controls; the run produces no candidates."""


# --------------------------------------------------------------- literature

_hits_cache: dict[str, int] = {}


def hits(query: str) -> int:
    """How many Europe PMC records match. -1 means the service could not be
    reached — callers must treat that as 'unknown', never as 'zero'."""
    if query in _hits_cache:
        return _hits_cache[query]
    try:
        d = _get_json(BASE, {"query": query, "format": "json", "pageSize": 1,
                             "resultType": "idlist"})
        n = int(d.get("hitCount", 0))
    except Exception:
        n = -1
    _hits_cache[query] = n
    time.sleep(0.2)                      # Europe PMC is free; be a good citizen
    return n


def co_mention(a: str, b: str) -> int:
    """Records that mention both terms. The novelty primitive: 0 means nobody
    has written the two down together, which is what makes a link a conjecture
    rather than a fact already on the shelf."""
    return hits(f'"{a}" AND "{b}"')


def prior_art(terms: list[str], topic: str = "") -> dict:
    """Is this claim already published? Returns the query, the count and the
    top papers so a reviewer can check rather than trust."""
    quoted = " AND ".join(f'"{t}"' for t in terms if t)
    q = f"{quoted} AND ({topic})" if topic else quoted
    try:
        d = _get_json(BASE, {"query": q, "format": "json", "pageSize": 3,
                             "resultType": "lite", "sort": "CITED desc"})
        papers = [{"title": a.get("title"), "year": a.get("pubYear"),
                   "pmid": a.get("pmid"), "cited": a.get("citedByCount")}
                  for a in (d.get("resultList") or {}).get("result", [])]
        return {"query": q, "hits": int(d.get("hitCount", 0)), "top": papers}
    except Exception as e:
        return {"query": q, "hits": -1, "error": str(e)[:120]}


# A claim with this many papers behind it is not a conjecture. Deliberately
# low: two independent reports is enough to say somebody got there first.
KNOWN_HITS = 3


# ------------------------------------------------------------------ scoring

def hub_penalty(degree: int) -> float:
    """What to subtract for routing through a node of this degree.

    A gene that touches 40 things is a claim; one that touches 4,000 is a
    filing category. The penalty is gentle to ~200 and harsh past 1,000 so
    generic intermediates cannot carry a candidate on their own."""
    if degree <= 50:
        return 0.0
    if degree <= 200:
        return 6.0
    if degree <= 1000:
        return 18.0
    return 40.0


HUB_DROP = 2500     # above this an intermediate is discarded outright


# --------------------------------------------------------------- candidates

@dataclass
class Candidate:
    """One proposed claim, before anyone has judged it."""
    key: str                      # stable, so re-runs update instead of duplicating
    subject: str                  # the gene/disease/drug the claim is filed under
    title: str                    # one line a human can read
    score: float = 0.0
    evidence: dict = field(default_factory=dict)
    known: bool = False           # prior art says this is already published


@dataclass
class Control:
    """A known-true answer the generator must recover before it is trusted."""
    name: str
    found: bool = False
    detail: str = ""


def run_controls(ctx, controls: list[Control], need: int | None = None) -> dict:
    """Did the generator find the answers we already know?

    `need` defaults to a majority. Returns a verdict dict; the caller raises
    Abort when ok is False. An empty control set is never ok — a generator
    with no controls has not been tested."""
    tested = len(controls)
    found = [c for c in controls if c.found]
    want = need if need is not None else max(2, (tested + 1) // 2)
    ok = tested >= 2 and len(found) >= want
    for c in controls:
        ctx.log(f"  control {'PASS' if c.found else 'FAIL'}: {c.name}"
                + (f" — {c.detail}" if c.detail else ""))
    return {"ok": ok, "found": len(found), "tested": tested, "needed": want,
            "names": [c.name for c in controls if not c.found]}


def gate_prior_art(ctx, cand: Candidate, terms: list[str], topic: str = "") -> Candidate:
    """Attach prior art and mark the candidate known if somebody got there first.
    A failed lookup (hits -1) leaves the candidate alone rather than passing it:
    we never treat an unreachable service as evidence of novelty."""
    pa = prior_art(terms, topic)
    cand.evidence["prior_art"] = pa
    n = pa.get("hits", -1)
    if n >= KNOWN_HITS:
        cand.known = True
        cand.evidence["known_because"] = f"{n} Europe PMC records already pair these terms"
        ctx.log(f"  already published ({n} records) — filing as known: {cand.title}")
    elif n < 0:
        cand.evidence["prior_art_unchecked"] = True
    return cand


def file_candidates(ctx, miner: str, cands: list[Candidate], run_id=None) -> dict:
    """Write candidates into the shared review queue. Known ones are filed as
    `known` so they stay on record without consuming a reviewer's attention."""
    queued, already, new_ids = 0, 0, []
    for c in sorted(cands, key=lambda x: -x.score):
        status = "known" if c.known else "needs_review"
        cid, is_new = cj.upsert(c.key, miner, c.subject, c.title, c.score,
                                c.evidence, status=status, run_id=run_id)
        if c.known:
            already += 1
        elif is_new:
            queued += 1
            new_ids.append(cid)
    ctx.log(f"{queued} queued for review, {already} already published")
    return {"queued": queued, "known": already, "queued_ids": new_ids}
