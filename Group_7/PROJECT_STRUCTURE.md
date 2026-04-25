# Group_7 Project Structure

This project is organized to keep all runnable pipeline dependencies inside `Group_7` for GitHub upload.

## Core folders

- `app/` - Streamlit app, retrieval, persona simulation, scoring, and optimization UI.
- `crawler/scraper/` - Reddit phase-1 scraping and raw/final export script.
- `crawler/scripts/` - Labeling, aggregation, content-gap analysis, RAG utilities, and unified pipeline entry.
- `scripts/` - App-side data/vector pipeline utilities.
- `data_sourse/` - App-ready CSV artifacts (`all_features.csv`, `post_comment_aggregate.csv`, `content_gap.csv`).
- `5506/cleaned/` - Intermediate cleaned/features/labels/aggregation outputs used by crawler stages.

## Unified entrypoint

- `crawler/run_pipeline.py` -> delegates to `crawler/scripts/run_pipeline.py`

## Recommended run commands

1. Internal end-to-end pipeline:

```bash
python crawler/run_pipeline.py --provider dashscope
```

2. Include scraper stage:

```bash
python crawler/run_pipeline.py --run-scraper --provider dashscope --require-api-key
```

3. Include additional local extended stages:

```bash
python crawler/run_pipeline.py --run-extended --provider dashscope --require-api-key
```
