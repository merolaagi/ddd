"""Neo4j knowledge-graph access (PrimeKG schema). Optional: everything else
works when Neo4j isn't running."""
from __future__ import annotations

from .config import NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER

TYPE_LABEL = {
    "gene/protein": "Gene", "drug": "Drug", "disease": "Disease",
    "effect/phenotype": "Phenotype", "biological_process": "BioProcess",
    "molecular_function": "MolFunction", "cellular_component": "CellComponent",
    "pathway": "Pathway", "anatomy": "Anatomy", "exposure": "Exposure",
}

_driver = None


def driver():
    global _driver
    if _driver is None:
        from neo4j import GraphDatabase
        _driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    return _driver


def _q(cypher, **params):
    with driver().session() as s:
        return [r.data() for r in s.run(cypher, **params)]


def status():
    try:
        n = _q("match (n:Entity) return count(n) as nodes")[0]["nodes"]
        r = _q("match ()-[r:REL]->() return count(r) as rels")[0]["rels"]
        return {"connected": True, "uri": NEO4J_URI, "nodes": n, "relationships": r}
    except Exception as e:
        return {"connected": False, "uri": NEO4J_URI, "error": str(e)[:200]}


def search(name: str, limit: int = 10):
    return _q("""
        match (n:Entity) where toLower(n.name) contains toLower($name)
        return n.idx as idx, n.name as name, n.type as type, n.source as source
        order by size(n.name) limit $limit""", name=name, limit=limit)


def neighbors(name: str, relation: str | None = None, limit: int = 25):
    return _q("""
        match (n:Entity) where toLower(n.name) = toLower($name)
        with n limit 1
        match (n)-[r:REL]-(m:Entity)
        where $relation is null or r.relation = $relation or r.display = $relation
        return n.name as source, r.display as relation, m.name as target, m.type as target_type
        limit $limit""", name=name, relation=relation, limit=limit)


def relation_summary(name: str):
    return _q("""
        match (n:Entity) where toLower(n.name) = toLower($name)
        with n limit 1
        match (n)-[r:REL]-(m:Entity)
        return r.display as relation, m.type as target_type, count(*) as count
        order by count desc""", name=name)


def path(a: str, b: str, max_hops: int = 4):
    max_hops = max(1, min(int(max_hops), 5))
    rows = _q(f"""
        match (x:Entity) where toLower(x.name) = toLower($a) with x limit 1
        match (y:Entity) where toLower(y.name) = toLower($b) with x, y limit 1
        match p = shortestPath((x)-[:REL*..{max_hops}]-(y))
        return [n in nodes(p) | n.name + ' (' + n.type + ')'] as nodes,
               [r in relationships(p) | r.display] as relations""", a=a, b=b)
    return rows[0] if rows else {"nodes": [], "relations": []}


def degree(name: str) -> int:
    """How many edges a node carries. The forge charges for routing through
    high-degree nodes, so this is what tells a specific claim from a filing
    category."""
    rows = _q("""
        match (n:Entity) where toLower(n.name) = toLower($name) with n limit 1
        return count{ (n)-[:REL]-() } as d""", name=name)
    return rows[0]["d"] if rows else 0


def open_rings(a: str, b_types: list, c_types: list, limit: int = 40,
               hub_drop: int = 2500, ignore: list | None = None):
    """Swanson ABC pattern: things two hops from A that A does not touch directly.

    A-B and B-C are in the graph; A-C is not. Those open rings are where a
    claim can still be made. Intermediates above `hub_drop` edges are thrown
    out before they can connect everything to everything.

    `ignore` relaxes the no-direct-link rule for named C nodes, which is how
    the positive control hides a known A-C edge and checks we rediscover it."""
    return _q("""
        match (a:Entity) where toLower(a.name) = toLower($a) with a limit 1
        match (a)-[:REL]-(b:Entity) where b.type in $btypes
        with a, b, count{ (b)-[:REL]-() } as bdeg
        where bdeg <= $hub_drop
        match (b)-[:REL]-(c:Entity)
        where c.type in $ctypes and c.idx <> a.idx
          and (c.name in $ignore or not exists { (a)-[:REL]-(c) })
        with a, c, collect(distinct {name: b.name, type: b.type, degree: bdeg}) as vias
        with c, vias, size(vias) as n_via,
             size([v in vias where v.degree <= 200]) as n_specific
        return c.name as c_name, c.type as c_type, vias, n_via, n_specific
        order by n_specific desc, n_via desc limit $limit""",
              a=a, btypes=list(b_types), ctypes=list(c_types),
              limit=int(limit), hub_drop=int(hub_drop), ignore=list(ignore or []))


def testable_starts(node_type: str = "disease", partner_type: str = "drug",
                    min_partners: int = 6, limit: int = 15):
    """Entities with enough annotated partners of one type to control a miner on.

    A start point with two known drugs cannot be tested by anyone: hide one and
    there is nothing left to rank against. This finds the ones where a held-out
    test is possible at all, so a run is aimed rather than hopeful."""
    return _q("""
        match (a:Entity) where a.type = $ntype
        with a, count{ (a)-[:REL]-(b:Entity) where b.type = $ptype } as n
        where n >= $min
        return a.name as name, n as partners
        order by n desc limit $limit""",
              ntype=node_type, ptype=partner_type,
              min=int(min_partners), limit=int(limit))


def edge_types(a: str) -> dict:
    """Which target types a node actually links to, and how many of each.
    Routing a miner through types a node does not have is how a run fails for
    reasons that have nothing to do with the biology."""
    rows = _q("""
        match (n:Entity) where toLower(n.name) = toLower($a) with n limit 1
        match (n)-[:REL]-(m:Entity)
        return m.type as type, count(*) as n""", a=a)
    return {r["type"]: r["n"] for r in rows}


def two_hop_support(a: str, partners: list, b_types: list, hub_drop: int = 2500):
    """How many non-hub intermediates each named partner shares with A.

    A control that tests a partner with zero shared intermediates measures
    nothing: no two-hop method can reach it. This is what lets the open-ring
    control say 'out of reach' instead of counting it as a miss."""
    if not partners:
        return {}
    rows = _q("""
        match (a:Entity) where toLower(a.name) = toLower($a) with a limit 1
        match (c:Entity) where c.name in $partners
        with a, c
        optional match (a)-[:REL]-(b:Entity)-[:REL]-(c)
        where b.type in $btypes and count{ (b)-[:REL]-() } <= $hub_drop
        return c.name as name, count(distinct b) as shared""",
              a=a, partners=list(partners), btypes=list(b_types), hub_drop=int(hub_drop))
    return {r["name"]: r["shared"] for r in rows}


def known_partners(a: str, c_types: list, limit: int = 12):
    """C nodes A *is* directly linked to — the held-out truth the open-ring
    control hides and then tries to recover."""
    return [r["name"] for r in _q("""
        match (a:Entity) where toLower(a.name) = toLower($a) with a limit 1
        match (a)-[:REL]-(c:Entity) where c.type in $ctypes
        return distinct c.name as name limit $limit""",
                                  a=a, ctypes=list(c_types), limit=int(limit))]


def drug_targets(drug: str, limit: int = 50):
    return _q("""
        match (d:Drug) where toLower(d.name) = toLower($drug) with d limit 1
        match (d)-[r:REL]-(g:Gene)
        return g.name as gene, r.display as relation limit $limit""", drug=drug, limit=limit)


def disease_candidate_targets(disease: str, limit: int = 25):
    """Naive target ranking: genes linked to the disease, scored by how many
    drugs already touch them (druggability proxy) and phenotype overlap."""
    return _q("""
        match (d:Disease) where toLower(d.name) = toLower($disease) with d limit 1
        match (d)-[:REL]-(g:Gene)
        optional match (g)-[:REL]-(drug:Drug)
        with g, count(distinct drug) as n_drugs
        optional match (g)-[:REL]-(p:Phenotype)
        return g.name as gene, n_drugs, count(distinct p) as n_phenotypes
        order by n_drugs desc, n_phenotypes desc limit $limit""", disease=disease, limit=limit)


def find_disease(name: str):
    """Best Disease node for a free-text name: exact match first, then shortest containing match."""
    rows = _q("""
        match (d:Disease) where toLower(d.name) = toLower($name) return d.name as name limit 1""", name=name)
    if rows:
        return rows[0]["name"]
    rows = _q("""
        match (d:Disease) where toLower(d.name) contains toLower($name)
        return d.name as name order by size(d.name) limit 1""", name=name)
    return rows[0]["name"] if rows else None


def gene_drugs(gene: str, limit: int = 8):
    return [r["drug"] for r in _q("""
        match (g:Gene) where g.name = $gene with g limit 1
        match (g)-[:REL]-(d:Drug) return distinct d.name as drug limit $limit""", gene=gene, limit=limit)]


def disease_drugs(disease: str, limit: int = 15):
    return _q("""
        match (d:Disease) where d.name = $disease with d limit 1
        match (d)-[r:REL]-(x:Drug)
        return x.name as drug, r.display as relation limit $limit""", disease=disease, limit=limit)


_COMPARTMENTS = [  # priority order; first keyword match wins
    ("nucleus",       ("nucle", "chromat")),
    ("membrane",      ("plasma membrane", "cell surface", "external side", "cell membrane")),
    ("mitochondrion", ("mitochond",)),
    ("er",            ("endoplasmic reticulum", "sarcoplasmic reticulum")),
    ("golgi",         ("golgi",)),
    ("extracellular", ("extracellular", "secreted", "basement membrane")),
    ("cytoplasm",     ("cytosol", "cytoplasm", "ribosom", "proteasome")),
]


def _compartment(cc_names):
    for comp, keys in _COMPARTMENTS:
        for cc in cc_names:
            lc = (cc or "").lower()
            if any(k in lc for k in keys):
                return comp
    return "cytoplasm"


def cell_view(disease: str, limit: int = 22):
    """A cell populated by a disease's target proteins, each placed in its real
    subcellular compartment from PrimeKG cellular-component annotations, plus the
    protein-protein links among them. Drives the Virtual Cell animation."""
    d = find_disease(disease)
    if not d:
        return {"found": False, "disease": disease}
    rows = _q("""
        match (dis:Disease {name:$d})-[:REL]-(g:Gene)
        with distinct g limit $limit
        optional match (g)-[:REL]-(cc:CellComponent)
        with g, collect(distinct cc.name) as ccs
        return g.name as gene, ccs as compartments,
               count{ (g)-[:REL]-(:Drug) } as drugs""", d=d, limit=int(limit))
    proteins = [{"gene": r["gene"], "compartment": _compartment(r["compartments"]),
                 "cc": r["compartments"][:4], "drugs": r["drugs"]} for r in rows]
    names = [p["gene"] for p in proteins]
    links = []
    if len(names) > 1:
        lr = _q("""
            match (a:Gene)-[:REL]-(b:Gene)
            where a.name in $names and b.name in $names and a.name < b.name
            return distinct a.name as a, b.name as b limit 80""", names=names)
        links = [[r["a"], r["b"]] for r in lr]
    comp_counts = {}
    for p in proteins:
        comp_counts[p["compartment"]] = comp_counts.get(p["compartment"], 0) + 1
    return {"found": True, "disease": d, "proteins": proteins, "links": links,
            "compartments": comp_counts}


def subgraph(center: str, depth: int = 1, limit: int = 60, relation: str | None = None):
    """Nodes + edges around a center entity, shaped for graph rendering.
    depth 1 = direct neighbors; depth 2 also expands one hop from those."""
    depth = max(1, min(int(depth), 2))
    limit = max(5, min(int(limit), 250))
    rows = _q(f"""
        match (c:Entity) where toLower(c.name) = toLower($center) with c limit 1
        match p = (c)-[:REL*1..{depth}]-(m:Entity)
        with c, relationships(p) as rels, nodes(p) as ns
        unwind range(0, size(rels)-1) as i
        with ns[i] as a, ns[i+1] as b, rels[i] as r
        where $relation is null or r.display = $relation or r.relation = $relation
        return distinct
          a.idx as a_idx, a.name as a_name, a.type as a_type,
          b.idx as b_idx, b.name as b_name, b.type as b_type,
          r.display as rel
        limit $limit""", center=center, relation=relation, limit=limit)
    if not rows:
        return {"center": center, "found": False, "nodes": [], "edges": []}
    nodes, edges, seen = {}, [], set()
    center_l = center.lower()
    for row in rows:
        for pfx in ("a", "b"):
            idx = row[f"{pfx}_idx"]
            if idx not in nodes:
                nm = row[f"{pfx}_name"]
                nodes[idx] = {"id": idx, "name": nm, "type": row[f"{pfx}_type"],
                              "label": TYPE_LABEL.get(row[f"{pfx}_type"], "Other"),
                              "center": nm.lower() == center_l}
        key = (row["a_idx"], row["b_idx"], row["rel"])
        rkey = tuple(sorted((row["a_idx"], row["b_idx"]))) + (row["rel"],)
        if rkey not in seen:
            seen.add(rkey)
            edges.append({"source": row["a_idx"], "target": row["b_idx"], "rel": row["rel"]})
    return {"center": center, "found": True, "nodes": list(nodes.values()), "edges": edges,
            "counts": {"nodes": len(nodes), "edges": len(edges)}}


# ---------------------------------------------------------------------------
# Enrichment writes: attach external evidence (Open Targets, ChEMBL) onto the
# graph. New nodes get a string idx like "ext:OpenTargets:STAT3" so they never
# collide with PrimeKG's integer idx, and existing PrimeKG nodes are reused by
# case-insensitive name match. Every external edge carries source + score.

def _label_for(type_name: str) -> str:
    return TYPE_LABEL.get(type_name, "Other")


def ensure_node(name: str, type_name: str, source: str, props: dict | None = None) -> str:
    """Return the idx of a node for (name,type), reusing a PrimeKG node by name
    if present, else creating an external one. Idempotent."""
    label = _label_for(type_name)
    rows = _q(f"match (n:{label}) where toLower(n.name)=toLower($name) return n.idx as idx limit 1", name=name)
    if rows:
        return rows[0]["idx"]
    ext_idx = f"ext:{source}:{label}:{name}"
    extra = props or {}
    _q(f"""merge (n:Entity {{idx:$idx}})
           set n:{label}, n.name=$name, n.type=$type, n.source=$source, n.external=true, n += $extra""",
       idx=ext_idx, name=name, type=type_name, source=source, extra=extra)
    return ext_idx


def merge_edge(a_idx, b_idx, relation: str, display: str, source: str, props: dict | None = None):
    base = {"relation": relation, "display": display, "source": source}
    base.update(props or {})
    _q("""match (a:Entity {idx:$a}) match (b:Entity {idx:$b})
          merge (a)-[r:REL {relation:$relation, source:$source}]->(b)
          set r += $props""", a=a_idx, b=b_idx, relation=relation, source=source, props=base)


def provenance() -> list[dict]:
    """How many edges came from each source (PrimeKG vs enrichment)."""
    return _q("""match ()-[r:REL]->()
                 return coalesce(r.source,'PrimeKG') as source, count(*) as edges
                 order by edges desc""")
