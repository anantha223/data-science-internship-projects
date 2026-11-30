import json, pathlib, sys, urllib.request
root = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from social import misinfo

BASE = "https://raw.githubusercontent.com/thiagorainmaker77/liar_dataset/master/"
folder = root / "data" / "liar"
folder.mkdir(parents=True, exist_ok=True)
for name in ("train.tsv", "test.tsv"):
    if not (folder / name).exists():
        urllib.request.urlretrieve(BASE + name, folder / name)
tr, te = misinfo.load(folder / "train.tsv"), misinfo.load(folder / "test.tsv")
metrics = misinfo.evaluate(misinfo.train(tr), tr, te)
(root / "results" / "misinfo_metrics.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2))
