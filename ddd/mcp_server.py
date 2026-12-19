"""MCP server: the agent layer. Any MCP client (Claude Desktop, claude.ai custom
connector via your Cloudflare Tunnel, local agents) can call these tools.

Run:  python -m ddd.mcp_server   (streamable HTTP on 127.0.0.1:47521/mcp)
"""
from __future__ import annotations

import asyncio
import hmac
import os
import time

from mcp.server.mcpserver import MCPServer

from . import __version__, kg, kg_model, store
from .armory import TOOLS, run_tool
from .company import charter as charter_mod
from .company import db as cdb
from .company import engine
from .company import conjectures as conj
from .company.paths import safe_report
from . import index_catalog, vcell
from .company import programs as company_programs
from .chem import describe
from .config import MCP_PORT
from .models import available_models
from .runner import predict, run
from .tasks import TASKS, available_tasks

mcp = MCPServer(
    name="ddd",
    version=__version__,
    instructions=(
        "ddd is a headless drug-discovery company. Start with company_overview to see the charter, "
        "departments, KPIs and schedules. company_run starts a department playbook and returns a run id; "
        "poll company_run_status, then read the report with company_report. "
        "Lower-level tools: describe_molecule for RDKit properties, "
        "predict_property for trained baseline predictions, run_benchmark to score a model "
        "on a task, leaderboard to compare, and the kg_* tools to reason over the PrimeKG "
        "knowledge graph (genes, drugs, diseases, phenotypes, pathways). armory_list and "
        "armory_run pull up on-demand tools such as site_recon (HAR capture + analysis + REA). "
        "Conjectures department: company_run('conjecture_mine_splice', {genes}) mines public splice "
        "junctions; then conjecture_queue gives you evidence packets — frame each as a falsifiable claim, "
        "argue against it, and call conjecture_review(keep|kill). Be a harsh skeptic. "
        "Predictions are "
        "fingerprint baselines on public data, not validated assays."
    ),
)


@mcp.tool()
def list_tasks() -> list[dict]:
    """List benchmark tasks with domain, metric, split rule and known caveat."""
    return available_tasks()


@mcp.tool()
def list_models() -> list[str]:
    """List models that can be benchmarked (local baselines and Ollama models)."""
    return available_models()


@mcp.tool()
def describe_molecule(smiles: str) -> dict:
    """RDKit description of a molecule: weight, logP, TPSA, H-bond donors/acceptors,
    QED, Lipinski violations and Bemis-Murcko scaffold."""
    return describe(smiles)


@mcp.tool()
def predict_property(task: str, smiles: list[str]) -> list[dict]:
    """Predict a task's property (e.g. bbbp, esol, lipo, clintox, bace, hiv) for up to
    50 SMILES with the random-forest baseline. Trains it on first use."""
    return predict(task, smiles[:50], "rf")


@mcp.tool()
def generate_molecules(target: str = "", seeds: list[str] | None = None,
                       organism: str | None = None, n: int = 12,
                       generations: int = 20, dock: bool = False) -> dict:
    """De-novo molecule design (our Chemistry42 analog). A graph genetic algorithm
    evolves novel, drug-like molecules in the neighbourhood of a target's known
    ChEMBL actives, scored by QED + synthetic accessibility + Ro5 + similarity.
    target: gene symbol to seed from (e.g. 'EGFR'); or pass explicit `seeds` SMILES.
    dock=True also docks the final elite vs the target if a Vina engine is configured.
    Returns ranked candidates with per-molecule reward components. Reward-guided search
    over public chemistry, not validated activity."""
    from . import generate as _gen
    return _gen.generate(target=target, seeds=seeds, organism=organism,
                         n=min(n, 30), generations=min(generations, 40), dock=dock)


@mcp.tool()
def molecule_3d(smiles: str, seed: int = 1) -> dict:
    """Generate a real 3D conformer for a molecule: ETKDGv3 distance-geometry
    embedding + MMFF94 minimisation (UFF fallback). Returns an MDL mol block with
    explicit hydrogens and the force-field energy — the molecule's actual shape,
    ready for a 3D viewer or docking. Energy is relative within one molecule, not
    a binding score."""
    from . import generate as _gen
    return _gen.embed3d(smiles, seed=seed)


@mcp.tool()
def protein_structure(target: str) -> dict:
    """Fetch a target's AlphaFold structure and PAE (the AlphaFold view). Resolves a
    gene symbol (or UniProt accession) to its precomputed AlphaFold DB model and
    returns the pLDDT-coloured PDB, mean pLDDT, confidence bands and the predicted
    aligned error matrix. Shows AlphaFold's existing prediction for a known protein —
    not a de-novo fold of a novel sequence. The PDB text can be large."""
    from .sources import structure
    r = structure.fetch(target)
    # keep the MCP payload lean: drop the full PDB text, keep the summary + PAE shape
    if r.get("ok"):
        r = dict(r)
        r["pdb_lines"] = len(r.get("pdb", "").splitlines())
        r.pop("pdb", None)
        if r.get("pae"):
            r["pae_shape"] = f"{len(r['pae'])}x{len(r['pae'][0])} (stride {r.get('pae_stride',1)})"
            r.pop("pae", None)
    return r


class _NullCtx:
    def log(self, *a): pass


@mcp.tool()
def fml_pathways() -> dict:
    """The pathway rule engine woven into ddd (the Intracellular scale): the
    metabolic pathways it reasons over, each with its reactions and knock-down
    behaviour. Returns id, name, species and a short description."""
    from .fml.pathways import PATHWAYS
    return {"count": len(PATHWAYS),
            "pathways": [{"id": p["id"], "name": p["name"], "species": p.get("species"),
                          "description": (p.get("description") or "")[:220]} for p in PATHWAYS.values()]}


@mcp.tool()
def pathways_druggable() -> dict:
    """The drug-research ingredient catalogue: every enzyme in the pathway library
    that has a known modulator, with its pathway, the disease its deficiency causes,
    and the drugs that already hit it. These are the starting points ddd's agents
    draw on for repurposing and analog design."""
    from .sources import pathways as pw
    return pw.druggable()


@mcp.tool()
def pathway_context(target: str, knockdown: bool = False) -> dict:
    """Drug-research ingredient from Fate Memory Lab's pathway library: given a target
    enzyme (gene symbol, e.g. XO, DHFR, TYMS), return the pathway it sits in, what it
    converts, the disease its deficiency causes, and the drugs that already modulate it
    (with mechanism) — real starting points for repurposing or analog design. With
    knockdown=True, also simulate knocking it down for mechanistic validation."""
    from .sources import pathways as pw
    ctx = pw.for_target(target)
    if not ctx:
        return {"found": False, "target": target,
                "note": "not an indexed enzyme in the FML pathway library"}
    if knockdown:
        kd = pw.knockdown(target)
        if kd:
            ctx["knockdown"] = kd
    return ctx


@mcp.tool()
def swarm_status() -> dict:
    """The self-running swarm at a glance: whether it's on, how many worker runs are
    in flight, the dynamic specialist agents it has spawned, the per-run stats, and
    the escalation inbox (worthy findings, unread first). This is how the supervisor
    'reports to us' — read it to see what the company turned up on its own."""
    from .company import swarm
    return swarm.status()


@mcp.tool()
def swarm_escalations(unread_only: bool = True, mark_read: bool = False, limit: int = 30) -> dict:
    """The supervisor's inbox of worthy findings (leads and notable results the swarm
    surfaced on its own). unread_only filters to new ones; mark_read=True marks the
    returned items read so they don't resurface. Each item links the report it came from."""
    from .company import swarm
    items = swarm.escalations(unread_only=unread_only, limit=limit)
    if mark_read and items:
        swarm.mark_read([e["id"] for e in items])
    return {"count": len(items), "escalations": items}


@mcp.tool()
def swarm_tick(max_dispatch: int = 1) -> dict:
    """Run one supervisor heartbeat now (instead of waiting for the timer): harvest
    finished runs, escalate worthy findings, spawn specialist agents for gaps, and
    dispatch new work. Returns what this tick did."""
    from .company import swarm
    summary, lines = swarm.tick(_NullCtx(), max_dispatch=max_dispatch)
    return {"ok": True, "summary": summary, "markdown": "\n".join(lines)}


@mcp.tool()
def swarm_configure(enabled: bool | None = None, batch_per_tick: int | None = None,
                    target_inflight: int | None = None, max_dynamic_agents: int | None = None,
                    escalate_leads: bool | None = None, escalate_findings: bool | None = None,
                    email_alerts: bool | None = None, explore_world: bool | None = None,
                    world_batch: int | None = None, world_reserve: int | None = None) -> dict:
    """Tune the swarm (persists to the charter): turn it on/off, set how many runs it
    dispatches per tick and keeps in flight, cap dynamic agents, choose what escalates
    (leads and/or notable findings) and whether to email, and control world exploration
    (explore_world = go beyond the focus diseases by mining fresh topics from recent
    papers; world_batch = how many to pick up per scout). Returns the new config."""
    from .company import swarm
    return swarm.configure(enabled=enabled, batch_per_tick=batch_per_tick,
                           target_inflight=target_inflight, max_dynamic_agents=max_dynamic_agents,
                           escalate_leads=escalate_leads, escalate_findings=escalate_findings,
                           email_alerts=email_alerts, explore_world=explore_world,
                           world_batch=world_batch, world_reserve=world_reserve)


@mcp.tool()
def ask_ddd(question: str) -> dict:
    """Ask ddd in plain language — the mission-control concierge / overall helper.
    It explains what the app can do, reports what the swarm and the world scout are
    doing right now, lists what's been discovered from the literature or escalated to
    your inbox, and recommends what to do next. For a science request it starts the
    right playbook and returns a run_id to poll with company_run_status. Examples:
    "what's happening right now?", "what has the world scout found?",
    "what should I do next?", "is TYK2 worth pursuing?",
    "find me a drug for pancreatic cancer"."""
    from .analyst import handle
    return handle(question)


@mcp.tool()
def discovery_mission(disease: str, max_targets_try: int = 4, want: int = 1, dock: bool = False) -> dict:
    """Run the whole pipeline with agents in tandem until something useful turns up: read the
    literature → scout each target's readiness → design novel drug-like analogs, looping over
    targets until a candidate clears the bar (QED ≥ 0.5, no Lipinski violation). Returns the
    lead target(s), the candidates that cleared the bar, and the trail of what was tried.
    Prioritisation from public data + reward-guided design, not a validated lead."""
    from .company import mission
    summary, lines = mission.run(_NullCtx(), disease, max_targets_try=max_targets_try,
                                 want=want, dock=dock)
    return {"ok": True, "summary": summary, "markdown": "\n".join(lines)}


@mcp.tool()
def literature_discovery(disease: str, design: bool = False, max_papers: int = 20) -> dict:
    """Agents read the research and return molecules. Reads the most-cited papers for a
    condition (Europe PMC), text-mines the genes/proteins and chemicals they discuss,
    ranks targets by evidence, and returns those targets' drug-like ChEMBL actives as
    candidate molecules — 'as close to a drug' as public assay data offers. With
    design=True it also evolves novel analogs for the lead target. Evidence + public
    assays, not a validated hit list."""
    from .company import litdiscovery as ld
    summary, lines = ld.discover(_NullCtx(), disease, max_papers=min(max_papers, 25), design=design)
    return {"ok": True, "summary": summary, "markdown": "\n".join(lines)}


@mcp.tool()
def target_intel(target: str) -> dict:
    """Target readiness dossier: is this target already solved/drugged, or open space?
    Combines identity (UniProt), structure (AlphaFold + experimental PDB), and
    druggability (ChEMBL actives + Open Targets known drugs) into a verdict
    (open space / lightly explored / emerging / crowded) with a recommended move.
    The 'is this worth pursuing' answer."""
    from .company import target_intel as ti
    summary, lines = ti.dossier(_NullCtx(), target)
    return {"ok": True, "summary": summary, "markdown": "\n".join(lines)}


@mcp.tool()
def identify_sequence(sequence: str) -> dict:
    """Identify a raw protein sequence: blastp vs UniProtKB -> top matches, and if it's
    a near-exact match to a known protein, its full target dossier. The 'what protein
    did we just find, and is it already worked on' lookup. Asynchronous BLAST; may take
    up to ~2 minutes."""
    from .company import target_intel as ti
    summary, lines = ti.identify(_NullCtx(), sequence)
    return {"ok": True, "summary": summary, "markdown": "\n".join(lines)}


@mcp.tool()
def structure_watch(targets: list[str] | str) -> dict:
    """Re-check a watchlist of targets (genes/UniProt) for newly released experimental
    structures or drugs and diff against the last snapshot. Built for scheduled runs —
    call company_schedule on the 'structure_watch' playbook to run it periodically."""
    from .company import target_intel as ti
    if isinstance(targets, list):
        targets = "\n".join(targets)
    summary, lines = ti.watch(_NullCtx(), targets)
    return {"ok": True, "summary": summary, "markdown": "\n".join(lines)}


@mcp.tool()
async def run_benchmark(task: str, model: str = "rf", sample: int | None = None) -> dict:
    """Train/evaluate a model on a task's held-out scaffold split and record the score.
    model: 'rf', 'logreg' or 'ollama:<name>'. sample limits LLM test molecules (default 100)."""
    return await asyncio.to_thread(run, task, model, sample)


@mcp.tool()
def leaderboard(task: str | None = None) -> dict:
    """Best recorded score per model, for one task or all tasks."""
    board = store.leaderboard(TASKS)
    if task:
        board = {task: board.get(task, [])}
    return {t: [{"model": r["model"], "metric": r["metric"], "score": r["score"],
                 "n_test": r["n_test"]} for r in rows] for t, rows in board.items()}


@mcp.tool()
def scoreboard() -> dict:
    """DDDBench-style aggregate: each model's 0-100 ddd score, broken down by
    category, averaged over all tasks run. A relative ranking, not absolute quality."""
    return store.scoreboard(TASKS)


@mcp.tool()
def kg_search(name: str, limit: int = 10) -> list[dict]:
    """Find knowledge-graph entities whose name contains the text."""
    return kg.search(name, limit)


@mcp.tool()
def kg_neighbors(name: str, relation: str | None = None, limit: int = 25) -> list[dict]:
    """Neighbors of an entity (exact name), optionally filtered by relation
    (e.g. 'target', 'indication', 'contraindication', 'associated with')."""
    return kg.neighbors(name, relation, limit)


@mcp.tool()
def kg_relation_summary(name: str) -> list[dict]:
    """Counts of an entity's relations by type, to see what is known about it."""
    return kg.relation_summary(name)


@mcp.tool()
def kg_path(a: str, b: str, max_hops: int = 4) -> dict:
    """Shortest mechanistic path between two entities (e.g. a drug and a disease)."""
    return kg.path(a, b, max_hops)


@mcp.tool()
def kg_subgraph(center: str, depth: int = 1, limit: int = 60, relation: str | None = None) -> dict:
    """Nodes and edges around an entity, shaped for graph rendering (the Lab's graph view
    uses this). depth 1 = direct neighbors, 2 also expands one more hop."""
    return kg.subgraph(center, depth, limit, relation)


@mcp.tool()
def kg_provenance() -> list[dict]:
    """Edge counts by source (PrimeKG vs enrichment from Open Targets, ChEMBL)."""
    return kg.provenance()


@mcp.tool()
def kg_hypothesis(a: str, b: str, max_hops: int = 4) -> dict:
    """Check a hypothesis: how plausible is a DIRECT link between two entities?
    Returns whether they're already linked, the shortest existing path, the
    shared-neighbour evidence and the standard link-prediction scores
    (common neighbours, Jaccard, Adamic-Adar). A model computed from the graph."""
    return kg_model.hypothesis(a, b, max_hops)


@mcp.tool()
def kg_predict_links(entity: str, target: str = "gene", k: int = 20) -> dict:
    """Generate hypotheses: rank NOVEL target-type nodes (gene/drug/disease/...)
    that the graph implies should link to `entity` but currently don't, by
    Adamic-Adar over the shared neighbourhood. New, testable predictions."""
    return kg_model.predict_links(entity, target, k)


@mcp.tool()
def opentargets_disease(disease: str, size: int = 25, write: bool = True) -> dict:
    """Open Targets evidence-weighted target associations for a disease (score 0-1).
    By default writes them into the knowledge graph as OpenTargets-sourced edges.
    Needs internet on the host."""
    from .sources import opentargets
    return opentargets.enrich_disease(disease, size, write)


@mcp.tool()
def opentargets_target_drugs(symbol: str, size: int = 25) -> dict:
    """Known drugs for a target from Open Targets (name, phase, mechanism of action)."""
    from .sources import opentargets
    return opentargets.target_known_drugs(symbol, size)


@mcp.tool()
def chembl_target_actives(symbol: str, standard_type: str = "IC50", limit: int = 50, write: bool = True) -> dict:
    """Potent measured compounds (pChEMBL>=6) for a target from ChEMBL. By default
    writes Compound-active->Gene edges into the graph. Needs internet on the host."""
    from .sources import chembl
    return chembl.enrich_target(symbol, standard_type, limit, write)


@mcp.tool()
def chembl_molecule(name: str) -> dict:
    """Look up a molecule in ChEMBL by name (ChEMBL id, SMILES, max clinical phase)."""
    from .sources import chembl
    return chembl.molecule(name)


@mcp.tool()
def kg_candidate_targets(disease: str, limit: int = 25) -> list[dict]:
    """Naive ranked target list for a disease: associated genes ordered by how many
    drugs already touch them and phenotype links. A starting point, not a verdict."""
    return kg.disease_candidate_targets(disease, limit)


@mcp.tool()
def armory_list() -> list[dict]:
    """List Tools Armory tools (recon, HAR capture/summary/payload, REA inspect, artifacts)
    with their parameters."""
    return [t.meta() for t in TOOLS.values()]


@mcp.tool()
async def armory_run(tool: str, args: dict | None = None) -> dict:
    """Run a Tools Armory tool by name, e.g. armory_run('site_recon', {'url': 'https://o3dc.org/'})
    or armory_run('har_payload', {'har': '<file>.har', 'match': 'data.json'})."""
    return await asyncio.to_thread(run_tool, tool, args or {})


@mcp.tool()
def company_roles() -> dict:
    """List the headless-company agent roles (scout, chemist, evaluator, curator)
    and the ADMET/activity models each discovery program applies."""
    return {"roles": company_programs.ROLES, "screen": [{"task": t, "label": l} for t, l in company_programs.SCREEN]}


@mcp.tool()
async def run_discovery_program(disease: str, molecules: list[str], top_targets: int = 15) -> dict:
    """Run a full program: disease -> candidate targets from PrimeKG -> molecule triage
    and ADMET/activity screen -> markdown report. Computational triage on public data,
    not validated and not a clinical recommendation."""
    return await asyncio.to_thread(company_programs.run_program, disease, molecules[:50], top_targets)


@mcp.tool()
def benchmark_index(category: str | None = None) -> dict:
    """The O3DC-style local benchmark index: open benchmarks, each with a known caveat.
    Optionally filter by category."""
    entries = index_catalog.load_index()
    if category:
        entries = [e for e in entries if e["category"].lower() == category.lower()]
    return {"entries": entries, "categories": index_catalog.categories()}


@mcp.tool()
def virtual_cell() -> dict:
    """The Virtual Cell multi-scale scaffold: six biological scales, which are live,
    and where each engine (e.g. Fate Memory Lab) plugs in."""
    return vcell.overview()


# ---------------------------------------------------------------- Conjectures

@mcp.tool()
def conjecture_queue(limit: int = 5, gene: str = "") -> dict:
    """Candidates waiting for review, highest score first, each with its full evidence
    packet (junction, motif, recurrence, coverage, tissue profile, current-Ensembl check,
    gene-level prior art, genome-browser links).

    Your job for each one, as a harsh skeptic:
      1. Try to explain it away: alignment artifact, paralog/pseudogene mismapping,
         intron retention noise, non-canonical motif, known isoform missing from
         Ensembl, already described in literature (search if you can).
      2. If it survives, write ONE falsifiable statement (what is true, where, and
         what would disprove it), the rationale, and a concrete cheap test
         (e.g. RT-PCR primers spanning the junction in the top tissue, long-read
         check in public data, minigene assay).
      3. Call conjecture_review(id, 'keep' | 'kill', ...). Kill liberally."""
    items = conj.listing("needs_review", limit=min(int(limit), 20), gene=gene)
    return {"counts": conj.counts(), "items": items}


@mcp.tool()
def conjecture_review(conjecture_id: int, verdict: str, statement: str = "", rationale: str = "",
                      test_plan: str = "", confidence: str = "") -> dict:
    """Record a verdict on a queued conjecture. verdict: 'keep', 'kill' or 'reopen'.
    keep requires a falsifiable `statement` and a `test_plan`. `rationale` should say
    why it survived (or, for kill, why it died). confidence: low | medium | high.
    Kept conjectures are published to /public/conjectures.html."""
    try:
        return conj.review(int(conjecture_id), verdict, statement, rationale, test_plan, confidence, "claude")
    except (ValueError, KeyError) as e:
        return {"error": str(e)}


@mcp.tool()
def conjectures_catalog(status: str = "kept", limit: int = 30) -> dict:
    """The conjecture catalog. status: kept | killed | known | needs_review | all."""
    return {"counts": conj.counts(), "items": conj.listing(status, limit=min(int(limit), 200)),
            "public_page": "/public/conjectures.html"}


@mcp.tool()
def company_overview() -> dict:
    """The company at a glance: charter, departments with their playbooks and last runs,
    KPIs, system status and the next scheduled runs."""
    return engine.overview()


@mcp.tool()
def company_run(playbook: str, params: dict | None = None) -> dict:
    """Start a department playbook in the background and return its run id. Playbooks:
    intel_watchlist_sweep, intel_recon {url}, bench_full_sweep {include_llm, llm_sample},
    bio_target_dossier {disease, top}, chem_molecule_triage {smiles, label},
    discovery_program {disease, molecules, top_targets}, pub_weekly_digest {days},
    conjecture_mine_splice {genes, compilation, min_samples, max_per_gene, mode, min_coverage}
    (mode 'excision' finds short cut-and-reseal scars: no intron floor, no motif requirement,
    microhomology checked),
    conjecture_open_ring {starts, max_per_start, limit, hub_drop} (two-hop PrimeKG links no
    paper has ever paired; proves itself on hidden known links before reporting anything)."""
    return {"run_id": engine.start(playbook, params or {}, trigger="mcp"),
            "next": "poll company_run_status(run_id); when done, company_report(report)"}


@mcp.tool()
def company_run_status(run_id: int) -> dict:
    """Status, summary, report file name and the agent log of one run."""
    r = cdb.run_get(run_id)
    if not r:
        return {"error": f"no run {run_id}"}
    r["log"] = (r.get("log") or "")[-3000:]
    return r


@mcp.tool()
def company_runs(limit: int = 20) -> list[dict]:
    """Recent runs across all departments (newest first)."""
    out = cdb.runs(limit)
    for r in out:
        r.pop("log", None)
    return out


@mcp.tool()
def company_report(name: str) -> str:
    """Read a run report (markdown) by file name."""
    return safe_report(name).read_text()


@mcp.tool()
def company_schedule(action: str, playbook: str | None = None, every: str | None = None,
                     params: dict | None = None, schedule_id: int | None = None) -> list[dict]:
    """Manage the company's schedules. action: 'list' | 'add' (playbook, every, params) |
    'pause' | 'resume' | 'delete' (schedule_id). every: 'hourly', 'daily HH:MM' or 'weekly mon HH:MM'
    in the Mac's local time. Returns the schedule list."""
    if action == "add":
        if playbook not in engine.PLAYBOOKS:
            raise ValueError(f"unknown playbook {playbook}")
        cdb.schedule_add(playbook, params or {}, every or "")
    elif action in ("pause", "resume"):
        cdb.schedule_set(schedule_id, enabled=(action == "resume"))
    elif action == "delete":
        cdb.schedule_set(schedule_id, delete=True)
    return cdb.schedules()


@mcp.tool()
def company_update_charter(update: dict) -> dict:
    """Change charter fields (mission, scope, non_goals, principles, watchlist, focus_diseases ...).
    Only the founder should ask for this; confirm with them before calling."""
    return charter_mod.save(update)


class _TokenGate:
    """ASGI wrapper used when DDD_MCP_TOKEN is set. A request is let in if either
    - its path is /mcp/<token> (the token is part of the connector URL), or
    - it sends 'Authorization: Bearer <token>'.
    OAuth discovery paths get 404 so clients don't assume a sign-in is needed.
    Every request is logged with the token redacted, plus why it was refused."""

    OAUTH_PATHS = ("/.well-known/oauth-protected-resource", "/.well-known/oauth-authorization-server",
                   "/.well-known/openid-configuration", "/register", "/authorize", "/token")

    def __init__(self, app, token):
        self.app, self.token = app, token
        self.secret_prefix = f"/mcp/{token}"

    @staticmethod
    async def _reply(send, status, body):
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": body})

    def _log(self, scope, status, note=""):
        client = (scope.get("client") or ("?", 0))[0]
        path = scope.get("path", "").replace(self.token, "<token>")
        print(f"{time.strftime('%H:%M:%S')} {client} {scope.get('method')} {path} -> {status}{' (' + note + ')' if note else ''}",
              flush=True)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope.get("path", "")
        if path.startswith(self.OAUTH_PATHS):
            self._log(scope, 404, "no OAuth on this server")
            return await self._reply(send, 404, b'{"error":"not found"}')

        ok, how = False, ""
        if path == self.secret_prefix or path.startswith(self.secret_prefix + "/"):
            ok, how = True, "token in URL"
            rest = path[len(self.secret_prefix):] or ""
            scope = dict(scope, path="/mcp" + rest, raw_path=("/mcp" + rest).encode())
        else:
            auth = dict(scope.get("headers") or []).get(b"authorization", b"").decode("latin-1")
            if hmac.compare_digest(auth.encode(), f"Bearer {self.token}".encode()):
                ok, how = True, "bearer header"
            elif not auth:
                how = "no Authorization header and no token in URL"
            elif not auth.startswith("Bearer "):
                how = "Authorization header present but doesn't start with 'Bearer '"
            elif path.startswith("/mcp/"):
                how = "token in URL doesn't match"
            else:
                how = f"bearer token doesn't match (got {len(auth) - 7} chars, expected {len(self.token)})"
        if not ok:
            self._log(scope, 401, how)
            return await self._reply(send, 401, b'{"error":"unauthorized"}')

        status = {}

        async def _send(msg):
            if msg["type"] == "http.response.start":
                status["code"] = msg["status"]
            await send(msg)
        await self.app(scope, receive, _send)
        self._log(scope, status.get("code", "?"), how)


def main():
    import uvicorn
    from mcp.server.transport_security import TransportSecuritySettings

    token = os.environ.get("DDD_MCP_TOKEN", "").strip()
    public_host = os.environ.get("DDD_MCP_PUBLIC_HOST", "").strip()
    security = None
    if public_host:
        security = TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=["127.0.0.1", f"127.0.0.1:{MCP_PORT}", "localhost", f"localhost:{MCP_PORT}", public_host],
            allowed_origins=[f"https://{public_host}", "https://claude.ai"])
        if not token:
            raise SystemExit("DDD_MCP_PUBLIC_HOST is set but DDD_MCP_TOKEN is empty: refusing to serve publicly without a token.")
    app = mcp.streamable_http_app(streamable_http_path="/mcp", transport_security=security)
    if token:
        app = _TokenGate(app, token)
    uvicorn.run(app, host="127.0.0.1", port=MCP_PORT, log_level="info", access_log=not token)


if __name__ == "__main__":
    main()
