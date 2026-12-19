"""The company engine: departments, playbook registry, run execution,
scheduler and the HQ overview."""
from __future__ import annotations

import os
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Callable

import httpx

from .. import kg, store
from ..armory import rea as rea_bridge
from ..armory.paths import list_artifacts
from ..config import OLLAMA_URL
from ..models import ollama_models
from ..tasks import TASKS
from . import charter as charter_mod
from . import db, playbooks as pb
from .paths import REPORTS, report_path

NARRATOR = os.environ.get("DDD_NARRATOR", "").strip()


@dataclass
class Department:
    id: str
    name: str
    agent: str
    mission: str
    kpis: list


DEPARTMENTS = [
    Department("intel", "Intelligence", "Scout",
               "Watch public AI drug-discovery platforms, capture what they expose and report what changed.",
               ["sites watched", "changes detected"]),
    Department("eval", "Evaluation", "Judge",
               "Run the benchmark suite on every model we can run, keep the leaderboard honest and catch regressions.",
               ["tasks covered", "models ranked"]),
    Department("bio", "Target Biology", "Cartographer",
               "Turn the knowledge graph into ranked, explained target hypotheses for the focus diseases.",
               ["dossiers written"]),
    Department("chem", "Chemistry", "Triage",
               "Profile candidate molecules fast: properties, ADMET-style predictions and red flags.",
               ["molecules triaged"]),
    Department("programs", "Discovery Programs", "Lead",
               "Run end-to-end programs: Scout ranks targets, Chemist and Evaluator screen molecules, Curator writes it up.",
               ["programs run"]),
    Department("pub", "Publishing", "Herald",
               "Publish the weekly digest, the open benchmark index and the public leaderboard page.",
               ["digests published"]),
    Department("ops", "Program Operations", "Producer",
               "Turn a validated lead into a runnable program: staged experiments, CRO tasks, outreach and "
               "milestones — the Pipeline-in-a-Person orchestration a solo founder needs.",
               ["programs planned"]),
    Department("conj", "Conjectures", "Skeptic",
               "Mine public genomics data (Snaptron/GTEx splice junctions first) for things that look new, "
               "auto-kill what current Ensembl already knows, and queue the survivors for Claude to frame, "
               "attack and keep or kill. Kept conjectures form the public catalog.",
               ["candidates queued", "conjectures kept"]),
    Department("swarm", "Swarm Supervisor", "Overseer",
               "Keep the worker agents busy on the focus diseases, judge their output, escalate what's worthy "
               "to the founder (inbox + email), and spawn new specialist agents to attack gaps. Always on.",
               ["escalations", "agents spawned"]),
]
DEPT = {d.id: d for d in DEPARTMENTS}


@dataclass
class Playbook:
    name: str
    title: str
    department: str
    description: str
    params: dict = field(default_factory=dict)
    fn: Callable = None

    def meta(self):
        return {k: v for k, v in self.__dict__.items() if k != "fn"}


PLAYBOOKS = {p.name: p for p in [
    Playbook("intel_watchlist_sweep", "Watchlist sweep", "intel",
             "Recon every watchlist page (HAR + analysis + REA) and diff against the previous capture.",
             {"run_rea": {"type": "bool", "default": True}}, pb.intel_watchlist_sweep),
    Playbook("intel_recon", "Recon one page", "intel",
             "Recon a single public page and compare it with its last capture.",
             {"url": {"type": "str"}, "run_rea": {"type": "bool", "default": True}}, pb.intel_recon),
    Playbook("bench_full_sweep", "Full benchmark sweep", "eval",
             "Every available task × every baseline (and optionally every Ollama model); flags regressions.",
             {"include_llm": {"type": "bool", "default": False}, "llm_sample": {"type": "int", "default": 50}},
             pb.bench_full_sweep),
    Playbook("deg_interpret", "DEG / gene-set interpretation", "bio",
             "Interpret a differential-expression gene set against the graph: which diseases and pathways "
             "it maps to, and which genes are druggable. Needs Neo4j + PrimeKG.",
             {"genes": {"type": "text", "default": "STAT1\nIRF1\nCXCL10\nGBP1\nTAP1\nIDO1\nCXCL9"},
              "disease": {"type": "str", "default": ""}},
             pb.deg_interpret),
    Playbook("swarm_tick", "Swarm tick", "swarm",
             "One heartbeat of the supervisor: harvest finished runs, escalate worthy findings (inbox + "
             "email), spawn specialist agents for gaps, and dispatch new work. Runs continuously on a timer.",
             {"max_dispatch": {"type": "int", "default": 1}}, pb.swarm_tick),
    Playbook("discovery_mission", "Discovery mission", "bio",
             "Agents in tandem: read the literature → scout each target (readiness) → design novel "
             "drug-like analogs, looping over targets until a candidate clears the bar (QED ≥ 0.5, no "
             "Lipinski violation). Runs the whole pipeline end to end until something useful turns up. "
             "Prioritisation, not a validated lead.",
             {"disease": {"type": "str", "default": "idiopathic pulmonary fibrosis"},
              "max_targets_try": {"type": "int", "default": 4},
              "want": {"type": "int", "default": 1},
              "design_n": {"type": "int", "default": 10},
              "dock": {"type": "bool", "default": False}},
             pb.discovery_mission),
    Playbook("literature_discovery", "Literature discovery", "bio",
             "Read the most-cited papers for a condition (Europe PMC), text-mine the targets and "
             "chemicals they discuss, rank targets by evidence, and return their drug-like ChEMBL "
             "actives as candidate molecules — optionally designing novel analogs for the lead target. "
             "Evidence + public assays, not a validated hit list.",
             {"disease": {"type": "str", "default": "idiopathic pulmonary fibrosis"},
              "max_papers": {"type": "int", "default": 20},
              "max_targets": {"type": "int", "default": 6},
              "max_compounds": {"type": "int", "default": 15},
              "design": {"type": "bool", "default": False}},
             pb.literature_discovery),
    Playbook("target_intel", "Target intelligence", "bio",
             "Readiness check for a target: is its structure solved (AlphaFold + experimental PDB), "
             "how drugged/crowded it is (ChEMBL + Open Targets), and a verdict — open space vs crowded. "
             "The 'is this worth pursuing' answer.",
             {"target": {"type": "str", "default": "EGFR"}}, pb.target_intel),
    Playbook("identify_sequence", "Identify sequence", "bio",
             "A raw protein sequence → what protein is it (blastp vs UniProtKB), and if it's a known "
             "protein, its full target dossier. The 'what did we just find' lookup.",
             {"sequence": {"type": "text", "default": ""}}, pb.identify_sequence),
    Playbook("structure_watch", "Structure watch", "bio",
             "Re-check a watchlist of targets for newly released experimental structures or drugs and "
             "diff against the last snapshot. Built to run on a schedule.",
             {"targets": {"type": "text", "default": "EGFR\nKRAS\nTP53"}}, pb.structure_watch),
    Playbook("bio_target_dossier", "Target dossier", "bio",
             "Ranked candidate targets, known drugs and graph context for a disease (needs Neo4j + PrimeKG).",
             {"disease": {"type": "str", "default": "idiopathic pulmonary fibrosis"}, "top": {"type": "int", "default": 12},
              "enrich": {"type": "bool", "default": True}},
             pb.bio_target_dossier),
    Playbook("chem_molecule_triage", "Molecule triage", "chem",
             "Properties, six baseline predictions and red flags for up to 50 SMILES.",
             {"smiles": {"type": "text", "default": "CC(=O)Oc1ccccc1C(=O)O\nCN1CCC[C@H]1c1cccnc1"},
              "label": {"type": "str", "default": ""}}, pb.chem_molecule_triage),
    Playbook("generative_design", "Generative design", "chem",
             "De-novo molecule design (our Chemistry42 analog): a graph genetic algorithm evolves novel, "
             "drug-like candidates for a target, seeded from its ChEMBL actives and scored by QED + "
             "synthesizability + Ro5 + similarity. Reward-guided search, not validated activity.",
             {"target": {"type": "str", "default": "EGFR"},
              "seeds": {"type": "text", "default": ""},
              "organism": {"type": "str", "default": ""},
              "n": {"type": "int", "default": 12},
              "generations": {"type": "int", "default": 20},
              "dock": {"type": "bool", "default": False}},
             pb.generative_design),
    Playbook("program_plan", "Program plan", "ops",
             "Turn a disease + modality into a staged experimental program: CRO task list, outreach drafts, "
             "milestones and go/no-go gates (small molecule or antibody). Grounded in ddd's target ranking.",
             {"disease": {"type": "str", "default": "LAMA2-related muscular dystrophy"},
              "modality": {"type": "str", "default": "antibody"},
              "lead": {"type": "str", "default": ""},
              "top": {"type": "int", "default": 8}},
             pb.program_plan),
    Playbook("antiviral_repurposing", "Antiviral repurposing", "programs",
             "For a respiratory virus: host-directed targets (entry/replication factors) → their ChEMBL "
             "inhibitors as repurposing candidates, triaged and ranked. Host-directed, not validated.",
             {"virus": {"type": "str", "default": "sars-cov-2"},
              "top": {"type": "int", "default": 8},
              "max_compounds": {"type": "int", "default": 20}},
             pb.antiviral_repurposing),
    Playbook("antibacterial_repurposing", "Antibacterial repurposing", "programs",
             "For a priority bacterium: validated bacterial targets (cell wall, DNA gyrase, folate, FAS) → "
             "their ChEMBL inhibitors as repurposing candidates, triaged and ranked. Not validated.",
             {"bacterium": {"type": "str", "default": "m. tuberculosis"},
              "max_compounds": {"type": "int", "default": 20}},
             pb.antibacterial_repurposing),
    Playbook("disease_repurposing", "Disease repurposing", "programs",
             "Any human disease (autoimmune, cancer, metabolic, neuro…): targets from the graph + Open "
             "Targets (plus novel link-prediction targets) → ChEMBL modulators ranked as repurposing "
             "candidates. Needs Neo4j + PrimeKG. Not validated.",
             {"disease": {"type": "str", "default": "rheumatoid arthritis"},
              "top": {"type": "int", "default": 10},
              "max_compounds": {"type": "int", "default": 20},
              "novel": {"type": "bool", "default": True}},
             pb.disease_repurposing),
    Playbook("discovery_program", "Discovery program", "programs",
             "Disease → PrimeKG targets → molecule triage and ADMET/activity screen → program report. "
             "Runs the molecule screen even when the graph is offline.",
             {"disease": {"type": "str", "default": "idiopathic pulmonary fibrosis"},
              "molecules": {"type": "text", "default": "CC(=O)Oc1ccccc1C(=O)O\nCN1CCC[C@H]1c1cccnc1"},
              "top_targets": {"type": "int", "default": 15}}, pb.discovery_program),
    Playbook("conjecture_mine_splice", "Splice-junction miner", "conj",
             "For each gene: splice junctions that no annotation knows yet recur across hundreds of GTEx "
             "(or TCGA/SRA) samples, via Snaptron — no downloads. Scores motif, recurrence, coverage and "
             "tissue specificity, auto-kills anything current Ensembl already has, and queues the rest "
             "for review (conjecture_queue). Leads, not discoveries.",
             {"genes": {"type": "text", "default": "MAPT\nSNCA\nAPP\nGRIN1\nNRXN1\nSCN1A\nCACNA1C\nSHANK3"},
              "compilation": {"type": "str", "default": "gtexv2"},
              "min_samples": {"type": "int", "default": 200},
              "max_per_gene": {"type": "int", "default": 4},
              "check_prior_art": {"type": "bool", "default": True},
              "mode": {"type": "str", "default": "splice"},
              "min_coverage": {"type": "str", "default": ""}},
             pb.conjecture_mine_splice),
    Playbook("conjecture_open_ring", "Open-ring miner", "conj",
             "Swanson ABC over PrimeKG: things two hops from a disease, gene or drug that it does "
             "not touch directly, and that no paper has ever paired with it. Charges for hub "
             "intermediates, counts Europe PMC co-mentions as the novelty gate, and proves itself "
             "on hidden known links before reporting anything. Questions, not findings.",
             {"starts": {"type": "text", "default": "idiopathic pulmonary fibrosis\nParkinson disease"},
              "max_per_start": {"type": "int", "default": 8},
              "limit": {"type": "int", "default": 40},
              "hub_drop": {"type": "int", "default": 2500},
              "report_type": {"type": "str", "default": ""}},
             pb.conjecture_open_ring),
    Playbook("pub_weekly_digest", "Weekly digest", "pub",
             "Summarise the week's runs, refresh repo activity for the open index and rebuild the public page.",
             {"days": {"type": "int", "default": 7}, "check_repos": {"type": "bool", "default": True}},
             pb.pub_weekly_digest),
]}

_slots = threading.Semaphore(2)


class Ctx:
    def __init__(self, run_id):
        self.run_id = run_id

    def log(self, line):
        db.run_log(self.run_id, line)


def _narrate(lines):
    """Optional executive summary from a local Ollama model (DDD_NARRATOR=<model>)."""
    if not NARRATOR:
        return None
    text = "\n".join(lines)[:12000]
    try:
        r = httpx.post(f"{OLLAMA_URL}/api/generate", timeout=240, json={
            "model": NARRATOR, "stream": False, "options": {"temperature": 0.2},
            "prompt": "Write a 3-5 sentence executive summary of this report for the founder. "
                      "Only state what the report says; no new facts.\n\n" + text})
        return r.json().get("response", "").strip() or None
    except Exception:
        return None


MAX_CHAIN = 2  # how many autopilot hops a single run may trigger


def recommend_next(playbook: str, summary) -> list:
    """What the agent should do next given a result. Each rec has a label, a
    reason, and either a `playbook` (chainable) or a `tool`; `auto` marks the
    ones autopilot may run on its own."""
    s = summary if isinstance(summary, dict) else {}
    recs = []
    if playbook == "bio_target_dossier":
        d = s.get("disease")
        if d:
            recs.append({"label": f"Rank compounds for {d}", "playbook": "disease_repurposing",
                         "params": {"disease": d}, "auto": True,
                         "why": "Turn these ranked targets into candidate drugs."})
            recs.append({"label": f"Draft a program plan for {d}", "playbook": "program_plan",
                         "params": {"disease": d}, "auto": False,
                         "why": "Lay out the staged experiments and CROs to validate these targets."})
    elif playbook in ("disease_repurposing", "antiviral_repurposing", "antibacterial_repurposing"):
        tgt = s.get("top_target")
        if tgt:
            recs.append({"label": f"Dock candidates against {tgt}", "tool": "dock",
                         "params": {"target": tgt}, "auto": False,
                         "why": "Add a structural binding score to the top target."})
        recs.append({"label": "Keep the ADMET/safety baselines current", "playbook": "bench_full_sweep",
                     "params": {}, "auto": False,
                     "why": "These baselines flag the candidates' tox and solubility."})
        dz = s.get("disease") or s.get("virus") or s.get("bacterium")
        if dz:
            recs.append({"label": f"Draft a program plan for {dz}", "playbook": "program_plan",
                         "params": {"disease": dz}, "auto": False,
                         "why": "Turn the ranked candidates into a staged, CRO-ready program (Pipeline-in-a-Person)."})
    elif playbook == "intel_watchlist_sweep":
        if s.get("changed"):
            recs.append({"label": "Publish an updated digest", "playbook": "pub_weekly_digest",
                         "params": {}, "auto": True,
                         "why": "A watched platform changed — refresh the public index and digest."})
    elif playbook == "bench_full_sweep":
        if s.get("regressions"):
            recs.append({"label": "Investigate regressions", "params": {}, "auto": False,
                         "why": f"{s['regressions']} task(s) scored worse than before — data or code changed."})
        recs.append({"label": "Publish the leaderboard", "playbook": "pub_weekly_digest",
                     "params": {}, "auto": False, "why": "Push the refreshed ddd score to the public page."})
    elif playbook in ("conjecture_mine_splice", "conjecture_open_ring"):
        if s.get("queue"):
            recs.append({"label": f"Review {s['queue']} queued conjecture(s)", "tool": "conjecture_queue",
                         "params": {}, "auto": False,
                         "why": "Claude frames each candidate as a falsifiable claim, plays skeptic, and keeps or kills it."})
    elif playbook == "discovery_program":
        d = s.get("disease")
        if d:
            recs.append({"label": f"Repurposing dossier for {d}", "playbook": "disease_repurposing",
                         "params": {"disease": d}, "auto": False,
                         "why": "Broaden from the screened set to all known modulators."})
    return recs


def _execute(run_id, book: Playbook, params, chain_depth: int = 0):
    ctx = Ctx(run_id)
    recs, ok = [], False
    with _slots:
        try:
            ctx.log(f"{DEPT[book.department].agent} starts {book.title}")
            summary, lines = book.fn(ctx, **params)
            recs = recommend_next(book.name, summary)
            if recs:
                lines += ["", "## Recommended next steps", ""]
                for r in recs:
                    tag = r.get("playbook") or r.get("tool")
                    lines.append(f"- **{r['label']}** — {r['why']}" + (f" (`{tag}`)" if tag else ""))
                if isinstance(summary, dict):
                    summary["next_actions"] = recs
            exec_sum = _narrate(lines)
            if exec_sum:
                lines = lines[:1] + ["", f"**Executive summary ({NARRATOR}):** {exec_sum}", ""] + lines[1:]
            path = report_path(book.name, run_id)
            path.write_text("\n".join(lines) + f"\n\n---\nRun r{run_id} · {book.name} · {time.strftime('%Y-%m-%d %H:%M')}\n")
            db.run_finish(run_id, "done", summary, path.name)
            ctx.log("Done")
            ok = True
        except Exception as e:
            ctx.log(f"Error: {e}")
            ctx.log(traceback.format_exc()[-800:])
            db.run_finish(run_id, "error", {"error": str(e)[:300]})
    # Autopilot: after the slot is freed, bounded and opt-in (charter "autopilot": true).
    if ok and chain_depth < MAX_CHAIN:
        try:
            if charter_mod.load().get("autopilot"):
                auto = next((r for r in recs if r.get("auto") and r.get("playbook")), None)
                if auto:
                    db.run_log(run_id, f"Autopilot → {auto['playbook']}")
                    start(auto["playbook"], auto["params"], trigger=f"autopilot r{run_id}", chain_depth=chain_depth + 1)
        except Exception as e:
            db.run_log(run_id, f"Autopilot skipped: {str(e)[:80]}")


def _clean(book: Playbook, params):
    params = dict(params or {})
    out = {}
    for k, spec in book.params.items():
        if k in params:
            out[k] = params[k]
        elif "default" in spec:
            out[k] = spec["default"]
        else:
            raise ValueError(f"{book.name} needs '{k}'")
    return out


def start(name: str, params: dict | None = None, trigger: str = "manual", chain_depth: int = 0) -> int:
    if name not in PLAYBOOKS:
        raise KeyError(f"unknown playbook '{name}'. Known: {', '.join(PLAYBOOKS)}")
    book = PLAYBOOKS[name]
    clean = _clean(book, params)
    run_id = db.run_create(name, DEPT[book.department].name, clean, trigger)
    threading.Thread(target=_execute, args=(run_id, book, clean, chain_depth), daemon=True).start()
    return run_id


# ---------------------------------------------------------------- scheduler

_sched_started = False


def _scheduler_loop():
    while True:
        try:
            for s in db.due_schedules():
                db.schedule_advance(s["id"], s["every"])
                try:
                    start(s["playbook"], s["params"], trigger=f"schedule #{s['id']} ({s['every']})")
                except Exception as e:
                    rid = db.run_create(s["playbook"], "Operations", s["params"], f"schedule #{s['id']}")
                    db.run_finish(rid, "error", {"error": str(e)[:300]})
        except Exception:
            pass
        time.sleep(30)


_SWARM_INTERVAL = int(os.environ.get("DDD_SWARM_INTERVAL", "900"))  # seconds between ticks


def _swarm_loop():
    time.sleep(45)  # let startup settle before the first tick
    while True:
        try:
            if charter_mod.load().get("swarm", {}).get("enabled", True):
                start("swarm_tick", {}, trigger="swarm timer")
        except Exception:
            pass
        time.sleep(max(60, _SWARM_INTERVAL))


def start_scheduler():
    global _sched_started
    if _sched_started:
        return
    _sched_started = True
    db.mark_orphans()
    db.seed_default_schedules()
    threading.Thread(target=_scheduler_loop, daemon=True).start()
    threading.Thread(target=_swarm_loop, daemon=True).start()


# ---------------------------------------------------------------- overview

def overview() -> dict:
    c = charter_mod.load()
    runs = db.runs(300)
    board = store.leaderboard(TASKS)
    week = time.time() - 7 * 86400
    depts = []
    for d in DEPARTMENTS:
        mine = [r for r in runs if r["department"] == d.name]
        last = mine[0] if mine else None
        depts.append({**d.__dict__,
                      "playbooks": [p.meta() for p in PLAYBOOKS.values() if p.department == d.id],
                      "runs_total": len(mine),
                      "last_run": {k: last[k] for k in ("id", "playbook", "status", "started", "finished", "report", "summary")} if last else None})
    arts = list_artifacts()
    k = kg.status()
    scheds = db.schedules()
    nxt = sorted((s for s in scheds if s["enabled"]), key=lambda s: s["next_run"] or 1e18)
    return {
        "charter": c,
        "departments": depts,
        "kpis": {
            "tasks_benchmarked": len(board),
            "models_ranked": len({r["model"] for rows in board.values() for r in rows}),
            "runs_7d": sum((r["started"] or 0) >= week for r in runs),
            "failed_7d": sum((r["started"] or 0) >= week and r["status"] == "error" for r in runs),
            "captures": len(arts["har"]),
            "reports": len(list(REPORTS.glob("*.md"))),
            "kg_nodes": k.get("nodes") if k.get("connected") else None,
        },
        "systems": {
            "knowledge_graph": k,
            "ollama_models": ollama_models(),
            "narrator": NARRATOR or None,
            "rea": rea_bridge.available(),
        },
        "next_scheduled": [{"playbook": s["playbook"], "every": s["every"], "next_run": s["next_run"]} for s in nxt[:5]],
        "swarm": _swarm_overview(),
    }


def _swarm_overview():
    try:
        from . import swarm
        st = swarm.status()
        return {"enabled": st["enabled"], "inflight": st["inflight"], "unread": st["unread"],
                "dynamic_agents": len(st["dynamic_agents"]), "stats": st["stats"],
                "interval_s": _SWARM_INTERVAL}
    except Exception as e:
        return {"error": str(e)[:120]}
