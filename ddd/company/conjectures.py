"""Conjectures department: mine public genomics data for things that look new,
kill what is already known, and hand the survivors to a reasoner for review.

Division of labour (zero API spend):
  * Miners are deterministic code on public data (Snaptron, Ensembl, Europe PMC).
  * The hard reasoning (framing a falsifiable conjecture, playing skeptic,
    proposing a test) is done by Claude through the MCP tools conjecture_queue /
    conjecture_review, i.e. on the founder's Claude subscription in chat.
  * The founder curates: only 'kept' conjectures reach the public catalog.

First miner: unannotated splice junctions that recur across hundreds of GTEx
samples. Statuses: needs_review → kept | killed; 'known' = auto-killed because
current Ensembl already has it.
"""
from __future__ import annotations

import html
import json
import math
import sqlite3
import time
from collections import Counter

import httpx

from ..config import DB_PATH
from ..sources import ensembl, snaptron
from .paths import PUBLIC

SCHEMA = """
create table if not exists conjectures (
  id integer primary key autoincrement,
  key text unique not null,
  miner text not null,
  gene text,
  title text,
  status text not null default 'needs_review',
  score real default 0,
  evidence text,
  statement text,
  rationale text,
  test_plan text,
  confidence text,
  reviewer text,
  run_id integer,
  created real,
  updated real
);
create index if not exists conj_status on conjectures(status, score);
"""
STATUSES = ("needs_review", "kept", "killed", "known")


def conn():
    c = sqlite3.connect(DB_PATH, timeout=30)
    c.row_factory = sqlite3.Row
    c.executescript(SCHEMA)
    return c


def _row(r):
    if r is None:
        return None
    d = dict(r)
    if d.get("evidence"):
        try:
            d["evidence"] = json.loads(d["evidence"])
        except Exception:
            pass
    return d


def upsert(key, miner, gene, title, score, evidence, status="needs_review", run_id=None) -> tuple[int, bool]:
    """Insert a new candidate; never overwrite a reviewed one. Returns (id, is_new)."""
    now = time.time()
    with conn() as c:
        r = c.execute("select id, status from conjectures where key=?", (key,)).fetchone()
        if r:
            if r["status"] in ("needs_review", "known"):
                c.execute("update conjectures set score=?, evidence=?, status=?, updated=? where id=?",
                          (score, json.dumps(evidence), status, now, r["id"]))
            return r["id"], False
        cur = c.execute("insert into conjectures(key, miner, gene, title, status, score, evidence, run_id, created, updated)"
                        " values (?,?,?,?,?,?,?,?,?,?)",
                        (key, miner, gene, title, status, score, json.dumps(evidence), run_id, now, now))
        return cur.lastrowid, True


def get(cid: int):
    with conn() as c:
        return _row(c.execute("select * from conjectures where id=?", (cid,)).fetchone())


def listing(status: str = "needs_review", limit: int = 20, gene: str = ""):
    q, args = "select * from conjectures where 1=1", []
    if status and status != "all":
        q += " and status=?"
        args.append(status)
    if gene:
        q += " and gene=?"
        args.append(gene.upper())
    q += " order by score desc, id limit ?"
    args.append(int(limit))
    with conn() as c:
        return [_row(r) for r in c.execute(q, args).fetchall()]


def counts() -> dict:
    with conn() as c:
        rows = c.execute("select status, count(*) n from conjectures group by status").fetchall()
    out = {s: 0 for s in STATUSES}
    out.update({r["status"]: r["n"] for r in rows})
    return out


def review(cid: int, verdict: str, statement: str = "", rationale: str = "", test_plan: str = "",
           confidence: str = "", reviewer: str = "claude") -> dict:
    verdict = (verdict or "").lower().strip()
    if verdict not in ("keep", "kill", "reopen"):
        raise ValueError("verdict must be keep, kill or reopen")
    if verdict == "keep" and not (statement.strip() and test_plan.strip()):
        raise ValueError("a kept conjecture needs a falsifiable statement and a test_plan")
    status = {"keep": "kept", "kill": "killed", "reopen": "needs_review"}[verdict]
    with conn() as c:
        if not c.execute("select 1 from conjectures where id=?", (cid,)).fetchone():
            raise KeyError(f"no conjecture {cid}")
        c.execute("update conjectures set status=?, statement=coalesce(nullif(?,''),statement),"
                  " rationale=coalesce(nullif(?,''),rationale), test_plan=coalesce(nullif(?,''),test_plan),"
                  " confidence=coalesce(nullif(?,''),confidence), reviewer=?, updated=? where id=?",
                  (status, statement, rationale, test_plan, confidence, reviewer, time.time(), cid))
    if status == "kept" or verdict == "reopen":
        export_catalog()
    return get(cid)


# ------------------------------------------------------------------ scoring

def motif_class(left: str, right: str, strand: str) -> str:
    pair = f"{left}-{right}"
    if strand == "-":
        table = {"CT-AC": "GT-AG", "CT-GC": "GC-AG", "GT-AT": "AT-AC"}
    else:
        table = {"GT-AG": "GT-AG", "GC-AG": "GC-AG", "AT-AC": "AT-AC"}
    return table.get(pair, "non-canonical")


def junction_kind(j: dict) -> str:
    l, r = j["left_annotated"], j["right_annotated"]
    if l and r:
        return "novel_combination"      # both splice sites known, never paired (e.g. exon skipping)
    if l or r:
        return "alt_splice_site"        # one new 5' or 3' splice site
    return "novel_exon_or_cryptic"      # neither site known: unannotated exon, cryptic splicing, new gene


def tissue_profile(samples: list, compilation: str, max_samples: int = 250) -> dict:
    top = sorted(samples, key=lambda s: -s[1])[:max_samples]
    if not top:
        return {}
    tissues = snaptron.sample_tissues([s for s, _ in top], compilation)
    c = Counter(tissues.get(s) for s, _ in top if tissues.get(s))
    n = sum(c.values())
    if not n:
        return {}
    dist = [{"tissue": t, "share": round(k / n, 3), "n": k} for t, k in c.most_common(6)]
    return {"sampled": n, "top": dist, "specific": dist[0]["share"] >= 0.6 and n >= 30,
            "top_tissue": dist[0]["tissue"]}


MIN_INTRON_BP = 60      # below this a human intron cannot be spliced; it is an alignment artifact
MIN_COVERAGE = 3.0      # a junction carried by 1-2 reads per sample is misalignment noise

# --- excision mode -----------------------------------------------------------
# Cut-and-reseal events ("scars") are NOT spliceosomal, so the two assumptions the
# splice gates rest on do not hold: there is no minimum intron length (XBP1's known
# unconventional excision removes 26 nt) and the ends carry no GT-AG motif. Running
# a scar search under the splice gates silently discards exactly what it looks for.
MIN_EXCISION_BP = 4
MAX_EXCISION_BP = 1000
MIN_EXCISION_COVERAGE = 1.0


def implausible(j: dict, gene_strand: str | None = None, mode: str = "splice") -> str:
    """Reasons a junction cannot be *this gene's* event, independent of depth."""
    st = (j.get("strand") or "").strip()
    if st not in ("+", "-"):
        # an excision is not spliceosomal, so an unassigned strand is not fatal
        return "" if mode == "excision" else "strand unresolved — cannot be assigned to a transcript"
    if gene_strand and st != gene_strand:
        return f"antisense to the gene (junction {st}, gene {gene_strand})"
    if mode != "excision" and j.get("_motif") == "non-canonical":
        return "non-canonical splice dinucleotides"
    return ""


# Testis transcribes nearly every gene at low level ("transcriptional scanning"),
# so a testis-dominant junction is the expected background of any recurrence scan.
PROMISCUOUS_TISSUES = ("testis",)


def tissue_implausible(tissue: dict) -> str:
    t = (tissue.get("top_tissue") or "").lower()
    if tissue.get("specific") and any(p in t for p in PROMISCUOUS_TISSUES):
        return f"{tissue['top_tissue']}-dominant — promiscuous low-level transcription, not function"
    return ""


PARALOG_TOL = 200   # bp; alignment wobble around the exact gene-to-paralog distance


def paralog_offset_hit(span: int, offsets: list[dict], tol: int = PARALOG_TOL):
    """The paralog whose distance from this gene matches the junction's span, if any.
    Flagged rather than dropped: a real isoform could coincide with the offset, so the
    reviewer decides. It costs the candidate heavily in the score."""
    best = None
    for o in offsets:
        d = abs(span - o["offset"])
        if d <= tol and (best is None or d < best[0]):
            best = (d, o)
    return {"paralog": best[1]["paralog"], "offset": best[1]["offset"], "delta": best[0]} if best else None


def _flagcell(mode, par, mh):
    if mode == "excision":
        return f"**{mh['length']} bp ({mh['repeat']})**" if (mh and mh["length"] >= 4) else "—"
    return f"**{par['paralog']}**" if par else "—"


def excision_fail(j: dict, min_coverage: float = MIN_EXCISION_COVERAGE) -> str:
    """Length and depth gates for a cut-and-reseal event, not a spliced intron."""
    length = (j.get("end") or 0) - (j.get("start") or 0)
    if length < MIN_EXCISION_BP:
        return f"removed segment {length} bp — too short to call"
    if length > MAX_EXCISION_BP:
        return f"removed segment {length:,} bp — longer than a scar; this is a splicing-scale event"
    if (j.get("coverage_median") or 0) < min_coverage:
        return f"median coverage {j.get('coverage_median')} — below the floor"
    return ""


def sanity_fail(j: dict) -> str:
    """Why this junction cannot be a real splice event. '' means it passes."""
    length = (j.get("end") or 0) - (j.get("start") or 0)
    if length < MIN_INTRON_BP:
        return f"intron {length} bp — below the ~{MIN_INTRON_BP} bp minimum for a spliceable human intron"
    if (j.get("coverage_median") or 0) < MIN_COVERAGE:
        return f"median coverage {j.get('coverage_median')} — at or below read-level noise"
    return ""


def score_junction(j: dict, motif: str, kind: str, tissue: dict, known_now) -> float:
    # recurrence and depth are the two independent signals; depth was under-weighted
    # before, which collapsed every score onto the `kind` constant.
    s = min(25.0, 8 * math.log10(max(j["samples_count"], 1)))
    s += min(30.0, 10 * math.log2(1 + max(j["coverage_median"], 0)))
    s += {"GT-AG": 15, "GC-AG": 8, "AT-AC": 8}.get(motif, 0)
    s += {"novel_exon_or_cryptic": 10, "alt_splice_site": 8, "novel_combination": 5}[kind]
    if tissue.get("specific"):
        s += 10
    # no constant for "not in Ensembl": every queued candidate has it, so it
    # added nothing but made the scores look artificially high.
    return round(s, 1)


def prior_art(gene: str) -> dict:
    q = f'"{gene}" AND (splicing OR "splice variant" OR isoform OR "alternative exon")'
    try:
        r = httpx.get("https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                      params={"query": q, "format": "json", "pageSize": 3, "resultType": "lite",
                              "sort": "CITED desc"}, timeout=30)
        r.raise_for_status()
        d = r.json()
        papers = [{"title": a.get("title"), "year": a.get("pubYear"), "pmid": a.get("pmid"),
                   "cited": a.get("citedByCount")} for a in (d.get("resultList") or {}).get("result", [])]
        return {"query": q, "hits": d.get("hitCount", 0), "top": papers}
    except Exception as e:
        return {"query": q, "error": str(e)[:120]}


# ------------------------------------------------------------------ miner

def _genes(genes) -> list[str]:
    if isinstance(genes, str):
        genes = genes.replace(",", "\n").split()
    return [g.strip().upper() for g in genes if g and g.strip()][:40]


def mine_splice(ctx, genes, compilation: str = "gtexv2", min_samples: int = 200,
                max_per_gene: int = 4, check_prior_art: bool = True, run_id=None,
                mode: str = "splice", min_coverage: float | None = None) -> tuple[dict, list]:
    gl = _genes(genes)
    if not gl:
        raise ValueError("give one or more gene symbols")
    mode = (mode or "splice").strip().lower()
    if mode not in ("splice", "excision"):
        raise ValueError("mode must be 'splice' or 'excision'")
    min_cov = float(min_coverage) if min_coverage is not None else (
        MIN_EXCISION_COVERAGE if mode == "excision" else MIN_COVERAGE)
    lines = ["# Conjectures: splice-junction miner", "",
             f"Compilation **{compilation}** · genes: {', '.join(gl)} · junctions must be unannotated in "
             f"Snaptron and seen in ≥ {min_samples} samples.", "",
             "Each surviving junction becomes a candidate in the review queue. Claude frames, attacks and "
             "keeps or kills each one via `conjecture_queue` / `conjecture_review`.", ""]
    new, known, failed, queued = 0, 0, [], []
    dropped = Counter()

    # --- positive control: prove the Ensembl check can recognise a KNOWN junction ---
    # Without this, a broken lookup silently reports every junction as novel.
    calib, controls = {"ok": False, "tested": 0, "matched": 0, "offsets": ensembl.DEFAULT_OFFSETS}, []
    for g in gl:
        if len(controls) >= 5:
            break
        try:
            allj = snaptron.junctions(g, compilation, novel_only=False, min_samples=min_samples)
        except Exception as e:
            ctx.log(f"  {g}: Snaptron failed during calibration: {str(e)[:80]}")
            continue
        ann = sorted([j for j in allj if j["annotated"]], key=lambda j: -j["samples_count"])
        controls += [(j["chrom"], j["start"], j["end"]) for j in ann[:2]]
    if controls:
        calib = ensembl.calibrate(controls)
        ctx.log(f"Ensembl calibration: offsets {tuple(calib['offsets'])} recognised "
                f"{calib['matched']}/{calib['tested']} known junction(s) — "
                + ("trusted" if calib["ok"] else "NOT TRUSTED"))
    else:
        ctx.log("Ensembl calibration: no annotated control junctions available")

    if not calib["ok"]:
        lines += ["## Aborted — the novelty check failed its positive control", "",
                  f"Tried every ±1 coordinate convention against {calib['tested']} junction(s) that Snaptron "
                  f"already marks as annotated; the best recognised only {calib['matched']}. Until the Ensembl "
                  "lookup can identify a junction it is *supposed* to know, 'not in Ensembl' means nothing, so "
                  "nothing was queued.", "",
                  "Likely causes: Ensembl REST unreachable from this host, or a coordinate convention outside "
                  "±1. Check the run log above for the lookup error.", ""]
        return {"genes": gl, "compilation": compilation, "new_candidates": 0, "auto_killed_known": 0,
                "failed_genes": gl, "queue": counts()["needs_review"], "kept_total": counts()["kept"],
                "queued_ids": [], "aborted": "ensembl_calibration_failed",
                "calibration": {k: v for k, v in calib.items() if k != "offsets"}}, lines

    offsets = tuple(calib["offsets"])
    gate_txt = (f"removed segment {MIN_EXCISION_BP}-{MAX_EXCISION_BP} bp, median coverage ≥ {min_cov}, "
                "no splice-motif requirement" if mode == "excision"
                else f"intron ≥ {MIN_INTRON_BP} bp, median coverage ≥ {min_cov}")
    lines.insert(3, f"Novelty check calibrated: offsets {offsets} recognised {calib['matched']} of "
                    f"{calib['tested']} known junctions. Mode **{mode}** · gates: {gate_txt}.")
    lines.insert(4, "")

    for g in gl:
        ctx.log(f"Mining {g}")
        try:
            js = snaptron.junctions(g, compilation, novel_only=True, min_samples=min_samples)
        except Exception as e:
            ctx.log(f"  {g}: Snaptron failed: {e}")
            failed.append(g)
            continue
        js = [j for j in js if not j["annotated"]]
        for j in js:
            j["_motif"] = motif_class(j["left_motif"], j["right_motif"], j["strand"])
        # the gene's own strand, so antisense calls can be rejected outright
        ginfo = ensembl.gene(g) or {}
        gene_strand = {1: "+", -1: "-"}.get(ginfo.get("strand"))
        if gene_strand:
            ctx.log(f"  {g} is on the {gene_strand} strand")
        # distances to same-chromosome paralogs: a junction of that exact length is
        # mismapping between near-identical copies, not splicing
        try:
            par_offsets = ensembl.paralog_offsets(g)
        except Exception as e:
            par_offsets = []
            ctx.log(f"  paralog lookup skipped for {g}: {str(e)[:70]}")
        if par_offsets:
            ctx.log(f"  {g} has {len(par_offsets)} same-chromosome paralog offset(s); "
                    f"junctions within {PARALOG_TOL} bp of one will be flagged")
        # drop what cannot be this gene's splicing, before anything is scored or queued
        kept_js = []
        for j in js:
            why = (excision_fail(j, min_cov) if mode == "excision" else sanity_fail(j)) \
                or implausible(j, gene_strand, mode)
            if why:
                if why.startswith("intron"):
                    key = "intron shorter than %d bp" % MIN_INTRON_BP
                elif why.startswith("median coverage"):
                    key = "median coverage below %g" % min_cov
                elif why.startswith("removed segment"):
                    key = "outside the %d-%d bp scar range" % (MIN_EXCISION_BP, MAX_EXCISION_BP)
                elif why.startswith("antisense"):
                    key = "antisense to the gene"
                elif why.startswith("strand"):
                    key = "strand unresolved"
                else:
                    key = "non-canonical splice dinucleotides"
                dropped[key] += 1
                ctx.log(f"  dropped {j['chrom']}:{j['start']}-{j['end']} — {why}")
            else:
                kept_js.append(j)
        js = kept_js
        js.sort(key=lambda j: (j["_motif"] == "GT-AG", j["samples_count"], j["coverage_median"]), reverse=True)
        ctx.log(f"  {len(js)} unannotated junctions ≥ {min_samples} samples; checking top {min(len(js), max_per_gene)}")
        art = prior_art(g) if (check_prior_art and js) else {}
        gene_rows = []
        for j in js[:max_per_gene]:
            kind = junction_kind(j)
            ens = ensembl.check_junction(j["chrom"], j["start"], j["end"], offsets)
            tissue = tissue_profile(j["samples"], compilation)
            why_t = tissue_implausible(tissue)
            if why_t:
                dropped["promiscuous tissue (testis-dominant)"] += 1
                ctx.log(f"  dropped {j['chrom']}:{j['start']}-{j['end']} — {why_t}")
                continue
            known_now = ens.get("known")
            mh = None
            if mode == "excision":
                try:
                    mh = ensembl.microhomology(j["chrom"], j["start"], j["end"])
                except Exception:
                    mh = None
                if mh and mh["length"] >= 4:
                    ctx.log(f"  flagged {j['chrom']}:{j['start']}-{j['end']} — {mh['length']} bp "
                            f"microhomology ({mh['repeat']}); slippage explains it without an enzyme")
            par = paralog_offset_hit(j["end"] - j["start"], par_offsets)
            if par:
                ctx.log(f"  flagged {j['chrom']}:{j['start']}-{j['end']} — span matches the "
                        f"{g}-{par['paralog']} distance ({par['offset']:,} bp, off by {par['delta']})")
            sc = score_junction(j, j["_motif"], kind, tissue, known_now)
            if par:
                sc = round(sc - 25.0, 1)   # sinks to the bottom of the queue, still reviewable
            if mh and mh["length"] >= 4:
                sc = round(sc - 5.0 * min(mh["length"], 6), 1)
            loc = f"{j['chrom']}:{j['start']}-{j['end']}({j['strand']})"
            ev = {
                "gene": g, "junction": loc, "compilation": compilation, "kind": kind,
                "motif": j["_motif"], "raw_motif": f"{j['left_motif']}-{j['right_motif']}",
                "intron_length": j["length"], "samples_count": j["samples_count"],
                "coverage_median": j["coverage_median"], "coverage_sum": j["coverage_sum"],
                "donor_annotated_in_snaptron": j["left_annotated"] if j["strand"] != "-" else j["right_annotated"],
                "acceptor_annotated_in_snaptron": j["right_annotated"] if j["strand"] != "-" else j["left_annotated"],
                "ensembl": ens, "tissues": tissue, "prior_art": art, "paralog_offset": par,
                "microhomology": mh, "mode": mode,
                "links": {
                    "snaptron": f"{snaptron.BASE}/{compilation}/snaptron?regions={j['chrom']}:{j['start']}-{j['end']}",
                    "ensembl": f"https://www.ensembl.org/Homo_sapiens/Location/View?r={j['chrom'].removeprefix('chr')}:{j['start'] - 200}-{j['end'] + 200}",
                    "ucsc": f"https://genome.ucsc.edu/cgi-bin/hgTracks?db=hg38&position={j['chrom']}:{j['start'] - 200}-{j['end'] + 200}",
                },
            }
            status = "known" if known_now else "needs_review"
            title = f"{g}: {kind.replace('_', ' ')} junction {loc}"
            cid, is_new = upsert(f"splice:{compilation}:{loc}", "splice_junction", g, title, sc, ev, status, run_id)
            if known_now:
                known += 1
            elif is_new:
                new += 1
                queued.append(cid)
            gene_rows.append((cid, title, sc, j, kind, tissue, known_now, par, mh))
        if gene_rows:
            if "hits" in art:
                pa = f"{art['hits']} paper(s)"
            elif art.get("error"):
                pa = f"**lookup failed** — {art['error']}"
            else:
                pa = "not run"
            lines += [f"## {g}", "", f"Prior art (Europe PMC, splicing papers): {pa}", "",
                      "| id | junction | %s | kind | samples | median cov | top tissue | %s | in Ensembl now | score |"
                      % ("removed bp" if mode == "excision" else "intron bp",
                         "microhomology" if mode == "excision" else "paralog offset"),
                      "|---|---|---|---|---|---|---|---|---|---|"]
            for cid, title, sc, j, kind, tissue, kn, par, mh in gene_rows:
                tt = f"{tissue['top_tissue']} ({tissue['top'][0]['share']:.0%})" if tissue else "—"
                kn_s = {True: "yes (auto-killed)", False: "**no**", None: "unchecked"}[kn]
                lines.append(f"| c{cid} | {j['chrom']}:{j['start']}-{j['end']} | {j['end'] - j['start']:,} | "
                             f"{kind.replace('_', ' ')} | {j['samples_count']} | {j['coverage_median']} | "
                             f"{tt} | {_flagcell(mode, par, mh)} | {kn_s} | {sc} |")
            lines.append("")
    lines += ["## Caveats", "",
              "- A recurrent unannotated junction is a lead, not a discovery: it can be an alignment artifact, "
              "a pseudogene/paralog mismapping, intron-retention noise or a known isoform missing from Ensembl.",
              "- Tissue shares come from the highest-coverage samples only and are not normalised for how many "
              "samples GTEx has per tissue (brain and muscle are over-represented).",
              "- Prior-art counts are gene-level; a junction may be described in a paper even when absent from "
              "Ensembl. The reviewer must check.", ""]
    if dropped:
        lines += ["## Dropped before review (sanity gates)", "",
                  "These cannot be real splice events, so they never reached the queue.", "",
                  "| reason | junctions |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in dropped.most_common()]
        lines.append("")
    if snaptron.LAST_SAMPLE_HEADER:
        ctx.log("Snaptron sample columns: " + ", ".join(snaptron.LAST_SAMPLE_HEADER[:12]))

    c = counts()
    summary = {"genes": gl, "compilation": compilation, "new_candidates": new, "auto_killed_known": known,
               "failed_genes": failed, "queue": c["needs_review"], "kept_total": c["kept"],
               "queued_ids": queued, "dropped_by_sanity": sum(dropped.values()),
               "calibration": {"offsets": list(offsets), "matched": calib["matched"], "tested": calib["tested"]}}
    lines.insert(2, f"**{new} new candidates queued**, {known} auto-killed (already in current Ensembl), "
                    f"{sum(dropped.values())} dropped as impossible. Review queue now holds {c['needs_review']}.")
    lines.insert(3, "")
    return summary, lines


# ------------------------------------------------------------------ catalog

def export_catalog() -> str:
    kept = listing("kept", limit=500)
    rows = []
    for k in kept:
        ev = k.get("evidence") or {}
        links = ev.get("links") or {}
        lk = " · ".join(f'<a href="{html.escape(u)}">{html.escape(n)}</a>' for n, u in links.items())
        rows.append(f"""<article><h2>C{k['id']} · {html.escape(k.get('title') or '')}</h2>
<p class="st">{html.escape(k.get('statement') or '')}</p>
<p><b>Why it might be real:</b> {html.escape(k.get('rationale') or '')}</p>
<p><b>How to test it:</b> {html.escape(k.get('test_plan') or '')}</p>
<p class="m">Confidence: {html.escape(k.get('confidence') or 'unrated')} · {ev.get('samples_count', '?')} samples
in {html.escape(ev.get('compilation', ''))} · motif {html.escape(ev.get('motif', ''))} · {lk}</p></article>""")
    page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ddd conjectures</title><style>
body{{font:16px/1.5 -apple-system,system-ui,sans-serif;max-width:760px;margin:2rem auto;padding:0 1rem;color:#222;background:#faf9f7}}
h1{{font-size:1.6rem}} article{{border-top:1px solid #ddd;padding:1rem 0}} h2{{font-size:1.05rem;margin:.2rem 0}}
.st{{font-size:1.05rem;font-weight:600}} .m{{color:#666;font-size:.85rem}} a{{color:#8a6d1d}}</style></head><body>
<h1>ddd conjectures</h1>
<p>Machine-mined, human-curated hypotheses from public genomics data. Each is a lead to test, not a result.
Generated by ddd's Conjectures department (code miners + Claude review + founder curation).
Updated {time.strftime('%Y-%m-%d %H:%M')}. {len(kept)} kept.</p>
{''.join(rows) or '<p>No kept conjectures yet.</p>'}
</body></html>"""
    out = PUBLIC / "conjectures.html"
    out.write_text(page)
    return str(out)
