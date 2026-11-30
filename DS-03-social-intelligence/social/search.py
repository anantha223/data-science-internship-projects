"""Index processed posts in Elasticsearch so Kibana can search and chart them."""
import os

INDEX = "posts"
MAPPING = {"properties": {
    "text": {"type": "text"}, "author": {"type": "keyword"}, "language": {"type": "keyword"},
    "created_at": {"type": "date"}, "topic": {"type": "integer"}, "sentiment": {"type": "float"}}}


def actions(records):
    for r in records:
        yield {"_index": INDEX, "_id": r["id"],
               "_source": {k: r[k] for k in MAPPING["properties"] if r.get(k) is not None}}


def index_posts(records):
    from elasticsearch import Elasticsearch, helpers
    es = Elasticsearch(os.getenv("ES_URL", "http://localhost:9200"))
    if not es.indices.exists(index=INDEX):
        es.indices.create(index=INDEX, mappings=MAPPING)
    return helpers.bulk(es, actions(records))[0]
