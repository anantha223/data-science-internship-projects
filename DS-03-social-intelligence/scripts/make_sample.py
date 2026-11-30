"""Create SYNTHETIC posts (invented users and text) to demonstrate the pipeline offline."""
import json, pathlib, random
random.seed(0)
themes = ["battery charging phone battery drains fast", "football match team scored great goal",
          "monsoon rain flooding roads in the city"]
users = [f"user{i:02d}" for i in range(20)]
rows = []
for i in range(180):
    day = 1 + i % 10
    theme = 2 if day == 9 and i % 3 else random.randrange(3)
    words = themes[theme].split()
    rows.append({"id": str(i), "author": random.choice(users),
                 "reply_to": "user00" if random.random() < .35 else random.choice(users),
                 "created_at": f"2026-11-{day:02d}T12:00:00Z",
                 "text": " ".join(random.sample(words, 4)) + " https://example.com 🙂"})
path = pathlib.Path(__file__).resolve().parents[1] / "data" / "sample_posts.json"
path.write_text(json.dumps(rows, indent=1, ensure_ascii=False))
