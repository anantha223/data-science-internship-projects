"""User interaction graph: an edge means `source` replied to `target`."""
import os

import networkx as nx
from networkx.algorithms.community import louvain_communities


def build(interactions):
    g = nx.DiGraph()
    for source, target in interactions:
        if source and target and source != target:
            weight = g.get_edge_data(source, target, {}).get("weight", 0)
            g.add_edge(source, target, weight=weight + 1)
    return g


def influencers(g, top=10):
    return sorted(nx.pagerank(g, weight="weight").items(), key=lambda kv: -kv[1])[:top]


def communities(g):
    if not g:
        return []
    return [sorted(c) for c in louvain_communities(g.to_undirected(), weight="weight", seed=0)]


def load_neo4j(g):
    from neo4j import GraphDatabase
    auth = ("neo4j", os.environ["NEO4J_PASSWORD"])
    with GraphDatabase.driver(os.getenv("NEO4J_URI", "bolt://localhost:7687"), auth=auth) as driver:
        driver.execute_query(
            "UNWIND $rows AS r MERGE (a:User {id:r.s}) MERGE (b:User {id:r.t}) "
            "MERGE (a)-[e:REPLIED_TO]->(b) SET e.weight=r.w",
            rows=[{"s": s, "t": t, "w": d["weight"]} for s, t, d in g.edges(data=True)])
