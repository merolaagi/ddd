"""Open-ring mining: the oldest trick in literature-based discovery, done over
PrimeKG with a novelty gate and a held-out control.

Swanson's observation was that if A relates to B, and B relates to C, but
nobody has ever written A and C down together, the A-C link is a claim waiting
to be made. The pattern is easy; what makes it worth anything is the three
things that usually get left out:

  * Hub control. Route through "protein binding" and everything connects to
    everything. Intermediates are charged by degree and dropped above a ceiling.
  * A novelty gate that is a real measurement. An open ring in the graph is not
    novel if the literature closed it years ago, so every surviving pair is
    counted in Europe PMC before it reaches a reviewer.
  * A positive control. We hide a link A genuinely has, and check the miner
    puts it back. A miner that cannot recover a known partner is not ranking
    anything, and the run aborts instead of reporting its guesses.
"""
from __future__ import annotations

from .. import kg
from . import conjectures as cj
from .forge import (HUB_DROP, KNOWN_HITS, Candidate, Control,
                    co_mention, file_candidates, gate_prior_art, hub_penalty,
                    run_controls)

MINER = "open_ring"

# What we claim about each kind of start, and what we would route through to get
# there. The via list is a preference order, not a promise: it is intersected
# with the edge types the node actually has, because routing through a type the
# node does not carry is how a run fails for reasons unrelated to the biology.
REPORT = {"disease": "drug", "gene/protein": "disease", "drug": "disease"}
VIA_PREF = {
    "disease": ["gene/protein", "pathway", "biological_process", "effect/phenotype"],
    "gene/protein": ["pathway", "biological_process", "gene/protein", "effect/phenotype"],
    "drug": ["gene/protein", "pathway"],
}

# Below this many annotated partners of the reported type, a held-out test is
# impossible: hide one and too little is left to rank against.
MIN_CONTROLLABLE = 2

CONTROL_PROBE = 300   # how deep to rank the field when testing on hidden links


def _entity(name: str):
    """Resolve a free-text name to a PrimeKG node, or None."""
    rows = kg.search(name, limit=5)
    exact = [r for r in rows if (r.get("name") or "").lower() == name.lower()]
    return (exact or rows or [None])[0]


def _score(row: dict, novelty: int) -> tuple[float, dict]:
    """Convergent, specific and unwritten scores high; one promiscuous hop
    through a hub scores low even with a clean novelty count."""
    vias = row.get("vias") or []
    degs = [int(v.get("degree") or 0) for v in vias]
    kinds = {v.get("type") for v in vias}

    convergence = 12.0 * min(len(vias), 5)          # independent paths, capped
    breadth = 6.0 * (len(kinds) - 1)                # different kinds of evidence
    specificity = -(sum(hub_penalty(d) for d in degs) / max(len(degs), 1))

    if novelty < 0:
        nov = 0.0                                   # service unreachable: no credit
    elif novelty == 0:
        nov = 25.0
    elif novelty < KNOWN_HITS:
        nov = 10.0
    else:
        nov = -30.0

    actionable = 8.0 if row.get("c_type") == "drug" else 0.0
    score = convergence + breadth + specificity + nov + actionable
    return round(score, 1), {
        "convergence": round(convergence, 1), "breadth": round(breadth, 1),
        "specificity": round(specificity, 1), "novelty": round(nov, 1),
        "actionable": actionable, "median_via_degree": sorted(degs)[len(degs) // 2] if degs else 0}


def _route_for(ctx, name: str, etype: str, report_type: str = "") -> dict | None:
    """Build the route from the edges this node actually carries.

    Returns None when nothing usable is left, with the reason logged. The
    alternative — walking a hardcoded route through types the node does not
    have — produces a confident empty result, which is worse than an
    admitted one."""
    to_type = report_type or REPORT.get(etype)
    if not to_type:
        ctx.log(f"  no reported type defined for `{etype}`")
        return None
    have = kg.edge_types(name)
    wanted = VIA_PREF.get(etype, [])
    via = [t for t in wanted if have.get(t, 0) > 0]
    missing = [t for t in wanted if not have.get(t, 0)]
    if missing:
        ctx.log(f"  no {', '.join(missing)} edges on this node — routing through "
                f"{', '.join(via) if via else 'nothing'}")
    if not via:
        return None
    if not have.get(to_type, 0):
        ctx.log(f"  node has no {to_type} edges at all — nothing of the reported type to test on")
        return {"via": via, "to": [to_type], "to_type": to_type,
                "have": have, "partners_known": 0}
    return {"via": via, "to": [to_type], "to_type": to_type,
            "have": have, "partners_known": have.get(to_type, 0)}


def _controls(ctx, name: str, route: dict, hub_drop: int = HUB_DROP) -> tuple[list[Control], dict]:
    """Hide links A really has and see whether the miner ranks them well.

    This is a discrimination test, not a recall test. Asking whether a specific
    partner lands in an arbitrary top-N conflates two different things — how
    well the miner ranks, and how many candidates exist. Instead we hide every
    reachable partner at once, rank the whole field, and ask whether the true
    links come back in the top third.

    Partners with no non-hub intermediate shared with A are reported as out of
    reach rather than counted as misses: no two-hop method can find them, so
    testing against them measures nothing about this one."""
    partners = kg.known_partners(name, route["to"], limit=12)
    if not partners:
        ctx.log("  no known partners of the right type — cannot test this start point")
        return [], {"partners": 0, "reachable": 0}

    support = kg.two_hop_support(name, partners, route["via"], hub_drop=hub_drop)
    reachable = [p for p in partners if support.get(p, 0) > 0]
    out_of_reach = [p for p in partners if support.get(p, 0) == 0]
    if out_of_reach:
        ctx.log(f"  {len(out_of_reach)} of {len(partners)} known partners share no non-hub "
                f"intermediate — out of reach for any two-hop method, not counted")
    if len(reachable) < 2:
        ctx.log("  fewer than 2 reachable known partners — nothing to test the ranking against")
        return [], {"partners": len(partners), "reachable": len(reachable),
                    "out_of_reach": out_of_reach[:6]}

    picks = reachable[:5]
    rows = kg.open_rings(name, route["via"], route["to"],
                         limit=CONTROL_PROBE, hub_drop=hub_drop, ignore=picks)
    ranked = [(r["c_name"], *_score(r, 0)) for r in rows]
    ranked.sort(key=lambda x: -x[1])
    names = [r[0] for r in ranked]
    field = len(names)
    cut = max(3, field // 3)

    out = []
    for p in picks:
        rank = names.index(p) + 1 if p in names else 0
        ok = bool(rank) and rank <= cut
        out.append(Control(
            name=f"rank {p} (shares {support.get(p, 0)} intermediate(s))",
            found=ok,
            detail=(f"rank {rank} of {field}, top third is {cut}" if rank
                    else f"absent from a field of {field}")))
    return out, {"partners": len(partners), "reachable": len(reachable),
                 "tested": len(picks), "field": field, "top_third": cut,
                 "out_of_reach": out_of_reach[:6]}


def mine(ctx, starts, max_per_start: int = 8, limit: int = 40,
         hub_drop: int = HUB_DROP, report_type: str = "", run_id=None) -> tuple[dict, list]:
    """Mine open rings around each start entity. Returns (summary, report_lines)."""
    names = [s.strip() for s in str(starts).replace(",", "\n").split("\n") if s.strip()][:12]
    if not names:
        raise ValueError("give at least one disease, gene or drug to start from")

    if not kg.status().get("connected"):
        raise RuntimeError("PrimeKG (Neo4j) is not reachable — open-ring mining needs the graph. "
                           "Start Neo4j and run again.")

    lines = ["# Conjectures: open-ring miner", ""]
    lines.append("Two hops out in PrimeKG, where the graph has A-B and B-C but no A-C, and the "
                 "literature has never paired A with C. Intermediates above "
                 f"{hub_drop} edges are discarded; the rest are charged by degree.")
    lines.append("")

    all_cands, per_start, aborted, untestable = [], [], [], []
    for name in names:
        ent = _entity(name)
        if not ent:
            lines.append(f"## {name}\n\nNot in the graph — skipped.\n")
            continue
        etype = ent.get("type") or "disease"
        ctx.log(f"{ent['name']} ({etype}) — checking what this node is connected to")
        route = _route_for(ctx, ent["name"], etype, report_type)
        if not route:
            lines.append(f"## {ent['name']}")
            lines.append("")
            lines.append(f"**Skipped.** Nothing to route through: the node carries none of the edge "
                         f"types this method walks (`{'`, `'.join(VIA_PREF.get(etype, []))}`). "
                         "That is a property of the graph, not of the biology.")
            lines.append("")
            aborted.append(ent["name"])
            continue

        # A start with too few annotated partners of the reported type cannot be
        # controlled by anyone: hide one and nothing is left to rank against.
        if route["partners_known"] < MIN_CONTROLLABLE:
            ctx.log(f"  only {route['partners_known']} {route['to_type']} edge(s) — not testable, skipping")
            lines.append(f"## {ent['name']}")
            lines.append("")
            lines.append(f"**Not testable.** The graph gives it only "
                         f"{route['partners_known']} annotated {route['to_type']}(s), so a held-out "
                         "test cannot be built — hide one and there is nothing left to rank "
                         "against. This is a limit of the annotation, not a verdict on the entity, "
                         "and no method could do better here.")
            lines.append("")
            aborted.append(ent["name"])
            untestable.append({"start": ent["name"], "reported_type": route["to_type"],
                               "partners": route["partners_known"]})
            continue

        ctx.log(f"  routing {etype} → {'/'.join(route['via'])} → {route['to_type']}; "
                f"{route['partners_known']} known {route['to_type']}(s) to test on")
        controls, cstats = _controls(ctx, ent["name"], route, hub_drop=hub_drop)
        verdict = run_controls(ctx, controls)
        verdict.update(cstats)
        if not verdict["ok"]:
            aborted.append(ent["name"])
            lines.append(f"## {ent['name']}")
            lines.append("")
            if not verdict["tested"]:
                # No control could be built at all. That is untested, which is a
                # different thing from failed, and saying so matters.
                reach = verdict.get("reachable", 0)
                ctx.log(f"  no control could be built — not tested, reporting nothing")
                lines.append(f"**Not tested.** Of its {verdict.get('partners', 0)} annotated "
                             f"{route['to_type']}(s), only {reach} share any non-hub intermediate "
                             "with it, so there was nothing to hold out and rank against. The miner "
                             "was not run here — this is not a judgement that it would have failed.")
                untestable.append({"start": ent["name"], "reported_type": route["to_type"],
                                   "partners": verdict.get("partners", 0), "reachable": reach})
            else:
                msg = (f"{verdict['found']} of {verdict['tested']} hidden links ranked in the top "
                       f"third of a {verdict.get('field', '?')}-candidate field, needed "
                       f"{verdict['needed']}")
                ctx.log(f"  controls failed ({msg}) — reporting nothing for {ent['name']}")
                lines.append(f"**No candidates reported.** {msg.capitalize()}. The miner could not "
                             "rank links this entity genuinely has above the rest of the field, so "
                             "its ranking of unknown links carries no information here.")
            lines.append("")
            continue

        rows = kg.open_rings(ent["name"], route["via"], route["to"],
                             limit=limit, hub_drop=hub_drop)
        ctx.log(f"  controls passed {verdict['found']}/{verdict['tested']}; "
                f"{len(rows)} open rings — checking the literature on top {max_per_start}")

        kept = []
        for row in rows[:max_per_start]:
            c_name = row["c_name"]
            nov = co_mention(ent["name"], c_name)
            score, parts = _score(row, nov)
            vias = row.get("vias") or []
            cand = Candidate(
                key=f"ring:{ent['name']}|{c_name}".lower(),
                subject=c_name,
                title=f"{ent['name']} ↔ {c_name}: {len(vias)} shared intermediate(s), "
                      + ("literature unchecked" if nov < 0 else
                         "no paper pairs them" if nov == 0 else
                         f"{nov} paper(s) pair them"),
                score=score,
                evidence={"start": ent["name"], "start_type": etype, "partner": c_name,
                          "partner_type": row.get("c_type"), "intermediates": vias[:8],
                          "n_intermediates": len(vias), "co_mentions": nov,
                          "score_parts": parts, "route": route})
            cand = gate_prior_art(ctx, cand, [ent["name"], c_name])
            if nov >= KNOWN_HITS:
                cand.known = True
            kept.append(cand)
            all_cands.append(cand)

        lines.append(f"## {ent['name']}")
        lines.append("")
        oor = verdict.get("out_of_reach") or []
        ctl = (f"Controls: {verdict['found']} of {verdict['tested']} hidden known links ranked in the "
               f"top third of a {verdict.get('field', '?')}-candidate field.")
        if oor:
            ctl += (f" A further {len(oor)} known partner(s) share no non-hub intermediate with it, "
                    "so no two-hop method can reach them; they are not counted either way.")
        lines.append(ctl)
        lines.append("")
        lines.append("| partner | type | shared intermediates | median degree | papers pairing them | verdict | score |")
        lines.append("|---|---|---|---|---|---|---|")
        for c in sorted(kept, key=lambda x: -x.score):
            e = c.evidence
            via_txt = ", ".join(v.get("name", "?") for v in e["intermediates"][:3])
            if e["n_intermediates"] > 3:
                via_txt += f" +{e['n_intermediates'] - 3}"
            nov = e["co_mentions"]
            verdict_txt = ("literature unreachable" if nov < 0 else
                           "already published" if c.known else
                           "unwritten" if nov == 0 else f"thin ({nov})")
            lines.append(f"| {e['partner']} | {e['partner_type']} | {via_txt} | "
                         f"{e['score_parts']['median_via_degree']} | "
                         f"{'unchecked' if nov < 0 else nov} | "
                         f"{verdict_txt} | {c.score} |")
        lines.append("")
        per_start.append({"start": ent["name"], "rings": len(rows), "examined": len(kept),
                          "controls": verdict})

    # The novelty gate is the whole point. If Europe PMC never answered, every
    # "open ring" is just an unverified two-hop path, so nothing is queued —
    # the same rule that stops the splice miner when calibration fails.
    unchecked = sum(1 for c in all_cands if c.evidence.get("co_mentions", -1) < 0)
    if all_cands and unchecked == len(all_cands):
        ctx.log("Europe PMC unreachable for every candidate — novelty gate dead, queueing nothing")
        lines.append("## No candidates queued")
        lines.append("")
        lines.append(f"Europe PMC did not answer for any of the {len(all_cands)} pairs, so the "
                     "novelty gate never ran. Without it an open ring is only an unverified "
                     "two-hop path, which is not worth a reviewer's time. Nothing was queued. "
                     "Re-run when the service is reachable.")
        return ({"starts": names, "aborted": names, "per_start": per_start,
                 "new_candidates": 0, "already_published": 0, "queued_ids": [],
                 "queue": cj.counts().get("needs_review", 0),
                 "novelty_gate": "unreachable",
                 "next_actions": []}, lines)

    filed = file_candidates(ctx, MINER, all_cands, run_id)

    if untestable:
        want = untestable[0]["reported_type"]
        try:
            picks = kg.testable_starts("disease", want, min_partners=6, limit=10)
        except Exception:
            picks = []
        if picks:
            lines.append("## Start points that can actually be tested")
            lines.append("")
            lines.append(f"A held-out test needs several annotated {want}s to rank against. These "
                         "have them:")
            lines.append("")
            lines.append(f"| start | annotated {want}s |")
            lines.append("|---|---|")
            for r in picks:
                lines.append(f"| {r['name']} | {r['partners']} |")
            lines.append("")

    lines.append("## What this is and is not")
    lines.append("")
    lines.append("- An open ring is a **question**, not a finding. Two hops through a shared pathway "
                 "is the weakest kind of evidence there is; it earns a reviewer's attention and nothing more.")
    lines.append("- A zero co-mention count can mean nobody has looked, or it can mean the pairing is "
                 "wrong in a way that was obvious to everyone who might have written it down.")
    lines.append("- PrimeKG edges carry no direction and no effect size, so a ring cannot say whether "
                 "the partner would help or harm.")
    lines.append("")
    lines.append("## Recommended next steps")
    lines.append("")
    lines.append(f"- **Review {filed['queued']} queued conjecture(s)** — frame each as a falsifiable "
                 "claim, attack it, keep or kill. (`conjecture_queue`)")

    summary = {"starts": names, "aborted": aborted, "per_start": per_start,
               "new_candidates": filed["queued"], "already_published": filed["known"],
               "queued_ids": filed["queued_ids"],
               "queue": cj.counts().get("needs_review", 0),
               "next_actions": [{"label": f"Review {filed['queued']} queued conjecture(s)",
                                 "tool": "conjecture_queue", "params": {}, "auto": False,
                                 "why": "Each ring needs framing and attacking before it means anything."}]}
    return summary, lines
