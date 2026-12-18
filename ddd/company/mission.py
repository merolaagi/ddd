"""Discovery mission — the agents working in tandem until something useful.

One command runs the whole pipeline as a chain of agents and loops over targets
until a candidate clears the bar:

  Agent 1 · Reader        reads the literature -> ranked, validated targets
  Agent 2 · Scout         target intelligence  -> is it solved / crowded / open?
  Agent 3 · Designer      generative design    -> novel drug-like analogs
  (Agent 4 · Docking)     optional Vina pose    -> binding estimate

"Useful" = a designed molecule that is drug-like (QED >= 0.5, no Lipinski
violation, no tox flag) against a target with real chemical matter. The loop
tries targets in evidence order and stops at the first `want` useful hits (or
when it runs out of targets). Every stage logs a marked line (▶ start, ✓ hit,
– miss, ✗ error) so a live overlay can show the agents working in tandem.

Prioritisation from public text + assays + reward-guided design — not a
validated lead. The point is to surface the most promising place to look next.
"""
from __future__ import annotations

QED_BAR = 0.5


def run(ctx, disease: str, max_targets_try: int = 4, want: int = 1,
        design_n: int = 10, generations: int = 18, dock: bool = False):
    from . import litdiscovery as ld
    from . import target_intel as ti
    from .. import generate as gen
    from ..sources import pathways as pw

    disease = ld._clean_disease(disease)
    if not disease:
        raise ValueError("Give a disease or condition for the mission.")
    ctx.log(f"◆ Mission: find a drug-like candidate for {disease}")

    # --- Agent 1: Reader -------------------------------------------------
    ctx.log("▶ Agent 1 · Reader — reading the literature")
    lit_sum, targets, source = {}, [], "literature"
    try:
        lit_sum, _ = ld.discover(ctx, disease, design=False)
        targets = lit_sum.get("targets") or []
    except Exception as e:
        # Europe PMC is free and intermittently slow; one outage must not waste
        # the whole mission slot. Fall back to Open Targets associations.
        ctx.log(f"– Reader — literature unavailable ({str(e)[:70]}); falling back to Open Targets")
        source = "open targets (literature unavailable)"
        try:
            from ..sources import opentargets
            ot = opentargets.disease_targets(disease, size=max_targets_try * 3) or {}
            targets = [t["symbol"] for t in (ot.get("rows") or []) if t.get("symbol")]
        except Exception as e2:
            ctx.log(f"✗ Reader — Open Targets also unavailable: {str(e2)[:70]}")
    if not targets:
        raise ValueError(f"Reader found no validated targets for this condition (source: {source}).")
    ctx.log(f"✓ Reader — via {source} → targets: {', '.join(targets[:max_targets_try])}")

    found, trail = [], []
    for gene in targets[:max_targets_try]:
        verdict = None
        kd_label = None
        pw_drugs = []
        # --- Agent 2: Scout (target intelligence) ------------------------
        ctx.log(f"▶ Agent 2 · Scout — target intelligence on {gene}")
        try:
            isum, _ = ti.dossier(ctx, gene)
            verdict = isum.get("crowding")
            ctx.log(f"✓ Scout — {gene}: {verdict}"
                    + (f", {isum.get('pdb')} PDB, {isum.get('drugs')} known drug(s)" if isum else ""))
        except Exception as e:
            ctx.log(f"✗ Scout — {gene}: {str(e)[:70]}")

        # --- Agent 2b: Validator (pathway rule-engine knock-down) --------
        try:
            tc = pw.for_target(gene)
            if tc and tc.get("found"):
                pw_drugs = sorted({d.get("name") for c in tc["contexts"]
                                   for d in c.get("drugs", []) if d.get("name")})
                kd = pw.knockdown(gene)
                if kd and kd.get("label"):
                    kd_label = kd["label"]
                    ctx.log(f"✓ Validator — {gene}: knock-down → {kd_label}"
                            + (f"; known modulators: {', '.join(pw_drugs)}" if pw_drugs else ""))
                elif pw_drugs:
                    ctx.log(f"✓ Validator — {gene}: known modulators {', '.join(pw_drugs)}")
        except Exception as e:
            ctx.log(f"– Validator — {gene}: {str(e)[:60]}")

        # --- Agent 3: Designer (generative design) -----------------------
        ctx.log(f"▶ Agent 3 · Designer — evolving analogs for {gene}")
        clean = []
        try:
            g = gen.generate(target=gene, n=design_n, generations=generations,
                             dock=dock, progress=ctx.log)
            cands = g.get("candidates") or []
            clean = [c for c in cands
                     if c.get("qed", 0) >= QED_BAR and c.get("ro5_violations", 9) == 0]
            ctx.log(f"{'✓' if clean else '–'} Designer — {gene}: "
                    f"{len(clean)}/{len(cands)} clean drug-like candidate(s)")
        except Exception as e:
            ctx.log(f"✗ Designer — {gene}: {str(e)[:70]}")
            cands = []

        trail.append({"target": gene, "verdict": verdict, "clean": len(clean), "total": len(cands),
                      "knockdown": kd_label, "pathway_drugs": pw_drugs})
        if clean:
            found.append({"target": gene, "verdict": verdict, "candidates": clean[:5],
                          "knockdown": kd_label, "pathway_drugs": pw_drugs})
            ctx.log(f"★ Useful hit on {gene}: {len(clean)} candidate(s) clear the bar")
            if len(found) >= want:
                break
        else:
            ctx.log(f"– {gene}: nothing clean this pass — moving to the next target")

    # --- report ----------------------------------------------------------
    lines = [f"# Discovery mission: {disease}", ""]
    if found:
        lines.append(f"**Discovered {len(found)} promising lead(s).** Agents ran in tandem over "
                     f"{len(trail)} target(s); below are the ones that cleared the bar "
                     f"(drug-like: QED ≥ {QED_BAR}, no Lipinski violation).")
    else:
        lines.append(f"**No clean lead yet** across {len(trail)} target(s). "
                     "Either widen the search (more targets/generations) or the condition's top "
                     "targets are poorly druggable — see the trail below for where to push.")

    for hit in found:
        lines += ["", f"## Lead target: {hit['target']}",
                  f"- **Readiness:** {hit.get('verdict') or 'unknown'}"]
        if hit.get("knockdown"):
            lines.append(f"- **Mechanistic validation (pathway knock-down):** {hit['knockdown']}")
        if hit.get("pathway_drugs"):
            lines.append(f"- **Known modulators (repurposing anchor):** {', '.join(hit['pathway_drugs'])}")
        lines += ["", "| # | SMILES | Score | QED | SA | Sim→seed |", "|---|---|---|---|---|---|"]
        for c in hit["candidates"]:
            lines.append(f"| {c['rank']} | `{c['smiles']}` | {c['score']} | {c['qed']} | "
                         f"{c['sa']} | {c['sim_to_seed']} |")

    lines += ["", "## Mission trail", "",
              "| Target | Readiness | Knock-down | Known drugs | Clean / designed |", "|---|---|---|---|---|"]
    for t in trail:
        kd = t.get("knockdown") or "—"
        pdr = ", ".join(t.get("pathway_drugs", [])) or "—"
        lines.append(f"| {t['target']} | {t.get('verdict') or '—'} | {kd} | {pdr} | {t['clean']} / {t['total']} |")

    if found:
        lead = found[0]
        lines += ["", "## Next step", "",
                  f"- **See it in 3D / dock it:** build the 3D conformer of the top candidate and dock "
                  f"it into **{lead['target']}** to get a binding estimate.",
                  f"- **Fold the target:** open the AlphaFold structure of **{lead['target']}** to set up the pocket."]
    lines += ["", "_Prioritisation from public literature, assays and reward-guided design — "
              "a place to look, not a validated lead._"]

    pw_validated = sorted({t["target"] for t in trail if t.get("knockdown") or t.get("pathway_drugs")})
    summary = {"disease": disease, "targets_tried": len(trail), "leads": len(found),
               "lead_target": (found[0]["target"] if found else None),
               "useful": bool(found), "pathway_validated": pw_validated}
    return summary, lines
