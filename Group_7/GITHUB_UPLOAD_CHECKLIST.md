# GitHub Upload Checklist

Use this checklist before pushing the `Group_7` project.

## 1) Security and privacy

- [ ] Confirm `.env` and any real API keys are not committed.
- [ ] Search code for hardcoded `sk-` keys and remove them.
- [ ] Keep only `.env.example` with placeholder values.
- [ ] Ensure no personal local paths are required to run.

## 2) Repository size and cleanliness

- [ ] Generated outputs are ignored (`5506/cleaned/`, `vector_db/`, `*.faiss`, `*.parquet`, `*.sqlite3`).
- [ ] Large CSV outputs are not tracked (`data_sourse/*.csv`).
- [ ] `data_sourse/.gitkeep` exists to preserve directory structure.
- [ ] Log/cache/temp files are ignored.

## 3) Pipeline consistency

- [ ] Unified entry works: `python crawler/run_pipeline.py --help`
- [ ] Optional scraper stage works: `--run-scraper`
- [ ] Optional extended stage works: `--run-extended`
- [ ] App starts: `streamlit run app/main.py`

## 4) Documentation and reproducibility

- [ ] `README.md` contains quick-start steps and required outputs.
- [ ] `PROJECT_STRUCTURE.md` reflects current folder layout.
- [ ] `requirements.txt` includes all required dependencies.
- [ ] Commands are tested on a clean environment.

## 5) Final review before push

- [ ] Run `git status` and verify only expected files are staged.
- [ ] Remove accidental notebook outputs or local experiment files.
- [ ] Use clear commit message (what + why).
- [ ] Push to GitHub.
