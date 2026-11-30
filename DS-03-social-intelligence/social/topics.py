"""Topic discovery. BERTopic is the main method; TF-IDF + NMF is an offline fallback."""
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer


def bertopic_topics(texts):
    from bertopic import BERTopic
    model = BERTopic(language="multilingual")
    labels, _ = model.fit_transform(list(texts))
    return list(labels), {i: [w for w, _ in model.get_topic(i)[:6]] for i in set(labels) if i != -1}


def nmf_topics(texts, k=3):
    vec = TfidfVectorizer(stop_words="english")
    x = vec.fit_transform(texts)
    model = NMF(n_components=k, init="nndsvd", random_state=0, max_iter=500)
    weights = model.fit_transform(x)
    words = vec.get_feature_names_out()
    return weights.argmax(axis=1).tolist(), {
        i: [words[j] for j in row.argsort()[::-1][:6]] for i, row in enumerate(model.components_)}


def spikes(counts, window=3, factor=2.0, minimum=5):
    """Alert on days where a count exceeds `factor` times the recent average."""
    out = []
    for i in range(window, len(counts)):
        base = sum(counts[i - window:i]) / window
        if counts[i] >= minimum and counts[i] > factor * base:
            out.append(i)
    return out
