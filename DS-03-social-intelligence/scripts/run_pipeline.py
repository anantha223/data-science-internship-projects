"""clean -> language -> topics -> graph -> alerts. Optional flags use external models/services."""
import argparse, json, pathlib, sys
import pandas as pd
root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from social import clean, graph, topics

ap = argparse.ArgumentParser()
for flag in ("--sentiment", "--bertopic", "--neo4j", "--elastic"):
    ap.add_argument(flag, action="store_true")
args = ap.parse_args()
df = pd.DataFrame(json.loads((root / "data" / "sample_posts.json").read_text()))
df["text"] = df.text.map(clean.clean_text)
df["language"] = df.text.map(clean.language)
df["topic"], words = (topics.bertopic_topics if args.bertopic else topics.nmf_topics)(df.text)
if args.sentiment:
    from social import sentiment
    df["sentiment"] = sentiment.transformer_scorer()(df.text)
    sentiment.daily_trend(df).to_csv(root / "results" / "sentiment_trend.csv", index=False)
g = graph.build(zip(df.author, df.reply_to))
trend = df.groupby([df.created_at.str[:10], "topic"]).size().unstack(fill_value=0)
alerts = [{"topic": int(t), "day": trend.index[i]} for t in trend for i in topics.spikes(trend[t].tolist(), factor=1.5)]
report = {"data": "synthetic sample", "posts": len(df),
          "topic_method": "BERTopic" if args.bertopic else "TF-IDF + NMF",
          "topic_words": {str(k): v for k, v in words.items()},
          "top_influencers": graph.influencers(g, 5),
          "communities": len(graph.communities(g)), "alerts": alerts}
(root / "results" / "pipeline_report.json").write_text(json.dumps(report, indent=2))
trend.to_csv(root / "results" / "topic_trend.csv")
ax = trend.plot(marker="o", figsize=(9, 4), title="Posts per topic per day (synthetic data)")
ax.figure.tight_layout()
ax.figure.savefig(root / "results" / "topic_trend.png")
if args.neo4j:
    graph.load_neo4j(g)
if args.elastic:
    from social import search
    records = json.loads(df.to_json(orient="records"))
    print("indexed", search.index_posts(records))
print(json.dumps(report, indent=2))
