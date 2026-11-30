import pandas as pd

from social import clean, graph, misinfo, search, sentiment, topics


def test_clean_removes_noise_and_keeps_emoji_meaning():
    out = clean.clean_text("Hi @bob see https://x.com &amp; 😀")
    assert "http" not in out and "@bob" not in out and "grinning_face" in out


def test_language():
    assert clean.language("this is clearly a sentence written in the English language") == "en"
    assert clean.language("ok") == "unknown"


def test_graph_ranking():
    g = graph.build([("a", "hub"), ("b", "hub"), ("c", "hub"), ("hub", "a"), ("a", "a")])
    assert graph.influencers(g)[0][0] == "hub"
    assert not g.has_edge("a", "a")


def test_topics_separate_themes():
    texts = ["cricket bat wicket"] * 10 + ["rain flood storm"] * 10
    labels, _ = topics.nmf_topics(texts, k=2)
    assert len(set(labels[:10])) == 1 and labels[0] != labels[-1]


def test_spike_alert():
    assert topics.spikes([2, 2, 2, 20, 3]) == [3]


def test_daily_trend():
    df = pd.DataFrame({"created_at": ["2026-01-01", "2026-01-01"], "sentiment": [1.0, 0.0]})
    assert sentiment.daily_trend(df)["mean"].tolist() == [0.5]


def test_search_actions():
    action = next(search.actions([{"id": "1", "text": "hi", "author": "a"}]))
    assert action["_id"] == "1" and action["_source"] == {"text": "hi", "author": "a"}


def test_classifier_trains():
    df = pd.DataFrame({"text": ["miracle cure secret"] * 5 + ["official budget report"] * 5,
                       "label": [1] * 5 + [0] * 5})
    assert misinfo.train(df).predict(["secret miracle cure"])[0] == 1
