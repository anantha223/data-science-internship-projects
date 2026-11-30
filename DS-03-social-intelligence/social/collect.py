"""Collect Reddit and YouTube data through the official APIs and store the raw JSON.

Needs your own credentials in environment variables. Follow each API's terms of use,
and do not commit raw user data to a public repository.
"""
import argparse
import json
import os
import pathlib
import time

import requests

AGENT = "social-intel-student-project/0.1"


def get(url, tries=4, **kw):
    for attempt in range(tries):
        r = requests.get(url, timeout=30, **kw)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(float(r.headers.get("retry-after", 2 ** attempt)))
            continue
        if not r.ok:  # do not print the URL, which may contain an API key
            raise RuntimeError(f"request failed with status {r.status_code}")
        return r.json()
    raise RuntimeError("API kept failing or rate limiting")


def reddit(subreddit, limit=100):
    r = requests.post("https://www.reddit.com/api/v1/access_token",
                      auth=(os.environ["REDDIT_CLIENT_ID"], os.environ["REDDIT_CLIENT_SECRET"]),
                      data={"grant_type": "client_credentials"},
                      headers={"User-Agent": AGENT}, timeout=30)
    r.raise_for_status()
    headers = {"User-Agent": AGENT, "Authorization": f"bearer {r.json()['access_token']}"}
    return get(f"https://oauth.reddit.com/r/{subreddit}/new", headers=headers,
               params={"limit": min(limit, 100)})


def youtube(video_id, limit=100):
    return get("https://www.googleapis.com/youtube/v3/commentThreads",
               params={"part": "snippet", "videoId": video_id, "maxResults": min(limit, 100),
                       "key": os.environ["YOUTUBE_API_KEY"]})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("source", choices=["reddit", "youtube"])
    ap.add_argument("target", help="subreddit name or video id")
    args = ap.parse_args()
    payload = {"reddit": reddit, "youtube": youtube}[args.source](args.target)
    out = pathlib.Path("data/raw")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{args.source}_{int(time.time())}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False))
    print("saved", path)
