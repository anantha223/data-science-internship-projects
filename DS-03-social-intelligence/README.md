# Social Media Intelligence Pipeline (partial prototype)

## Status
| Milestone | Status |
|---|---|
| Reddit and YouTube collection, raw JSON | Code written; **not run** (needs credentials). Fetches one page per call |
| Cleaning, emojis, language detection | Implemented and tested |
| Multilingual transformer sentiment over time | Code written; model **not run**. Daily aggregation is tested |
| BERTopic | Code written; **not run**. TF-IDF + NMF fallback ran |
| PageRank and communities (NetworkX) | Implemented and run on synthetic data |
| Neo4j loading | Code written; **not run** |
| Misinformation classifier on LIAR | Trained and evaluated |
| Elasticsearch indexing | Code written; only document formatting tested |
| Spike alerts | Simple Python rule, run on synthetic data |
| Kibana dashboards | **Not built** (Docker service provided) |
| Spark NLP | **Not implemented**; cleaning uses Python |

## Architecture
Solid lines ran; dotted lines have not been run.
```mermaid
flowchart LR
  API[Reddit / YouTube APIs] -.-> RAW[Raw JSON]
  SAMPLE[Synthetic posts] --> CLEAN[Clean + language]
  CLEAN --> NMF[NMF topics] --> ALERT[Spike alerts]
  CLEAN -.-> BT[BERTopic]
  CLEAN -.-> SENT[XLM-R sentiment]
  SAMPLE --> NX[NetworkX ranking]
  NX -.-> NEO[Neo4j]
  CLEAN -.-> ES[Elasticsearch] -.-> KB[Kibana]
  LIAR[LIAR dataset] --> CLF[TF-IDF + logistic regression]
```
Raw API JSON is **not yet converted** into the pipeline's post format.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest
python scripts/train_misinfo.py   # downloads LIAR from a public GitHub mirror
python scripts/run_pipeline.py
```
Optional and untested: `pip install -r requirements-optional.txt`, set `NEO4J_PASSWORD`, run `docker compose up -d`, then `python scripts/run_pipeline.py --sentiment --bertopic --neo4j --elastic`.
Collection: `python -m social.collect reddit <subreddit>` or `python -m social.collect youtube <video_id>`.

## Data format
`data/sample_posts.json` holds invented posts: `id`, `author`, `reply_to`, `created_at` (ISO date), `text`.
The Elasticsearch index `posts` holds `text`, `author`, `language`, `created_at`, `topic`, `sentiment`.

## Results
### LIAR test set (1283 statements; trained on 10269)
| Metric | Model | Majority baseline |
|---|---|---|
| Accuracy | 0.620 | 0.567 |
| Macro F1 | 0.592 | 0.362 |
| ROC AUC | 0.675 | 0.500 |

Confusion matrix (rows = actual, columns = predicted; 0 = mostly accurate, 1 = misleading): `[[567, 160], [327, 229]]`.

This is a **weak baseline**, only modestly better than always guessing the majority class. It misses most misleading statements and must not be used to judge whether a claim is true. Labels were grouped into two classes, so scores are not comparable with six-class LIAR results. The dataset is not stored in this repository; its original sources retain copyright.

### Pipeline demo
The sample is synthetic, with distinct themes and a deliberately favoured user (`user00`) and a burst for one theme on day 9. These outputs show that the code runs; they say nothing about real social media or accuracy. `user00` ranked first. The alert rule flagged the day 9 burst and also flagged other days caused by random variation, so it needs tuning.

![Topic trend](results/topic_trend.png)

Files: `results/pipeline_report.json`, `results/test_output.txt`.

## Limitations and next steps
Convert raw API data to the post format, run sentiment and BERTopic, verify Neo4j and Elasticsearch, build Kibana dashboards, add Spark NLP, and evaluate language detection and sentiment. Pseudonymize authors and follow API retention rules before using real data.
