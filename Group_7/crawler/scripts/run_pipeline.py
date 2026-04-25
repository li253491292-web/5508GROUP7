import argparse
import getpass
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = Path(__file__).resolve().parent
SCRAPER_SCRIPT = PROJECT_ROOT / "crawler" / "scraper" / "reddit_phase1_scraper.py"
DATA_SOURCE_DIR = PROJECT_ROOT / "data_sourse"
APP_DATA_PIPELINE = PROJECT_ROOT / "scripts" / "data_pipeline.py"
CLEANED_DIR = PROJECT_ROOT / "5506" / "cleaned"
FEATURES_DIR = CLEANED_DIR / "features"
AGG_FILE = CLEANED_DIR / "aggregation" / "post_comment_aggregate.csv"
GAP_FILE = CLEANED_DIR / "content_gap" / "content_gap.csv"

INTERNAL_STAGES = [
    "post_feature.py",
    "comments_labels.py",
    "post_comment_aggregate.py",
    "content_gap.py",
]

EXTENDED_STAGES = [
    "combination.py",
    "combine_features.py",
    "content_gap_analysis.py",
    "RAG_medical_tourism.py",
    "rag_pipeline.py",
]


def _run_python(script_path: Path, env: dict, cwd: Path | None = None) -> None:
    if not script_path.exists():
        raise FileNotFoundError(f"Script not found: {script_path}")
    run_cwd = cwd or script_path.parent
    print(f"\n>>> Running {script_path}")
    subprocess.run([sys.executable, str(script_path)], cwd=str(run_cwd), env=env, check=True)


def _run_from_dir(base_dir: Path, script_name: str, env: dict) -> None:
    _run_python(base_dir / script_name, env=env, cwd=base_dir)


def _merge_feature_files() -> Path:
    files = sorted(FEATURES_DIR.glob("post_feature_*.csv"))
    if not files:
        raise FileNotFoundError(f"No feature files found under {FEATURES_DIR}")
    dfs = [pd.read_csv(f, low_memory=False) for f in files]
    merged = pd.concat(dfs, ignore_index=True)
    DATA_SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    output = DATA_SOURCE_DIR / "all_features.csv"
    merged.to_csv(output, index=False, encoding="utf-8-sig")
    print(f"Merged {len(files)} feature files -> {output} ({len(merged)} rows)")
    return output


def _sync_outputs_to_app() -> None:
    DATA_SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    _merge_feature_files()

    if not AGG_FILE.exists():
        raise FileNotFoundError(f"Missing aggregate file: {AGG_FILE}")
    shutil.copy2(AGG_FILE, DATA_SOURCE_DIR / "post_comment_aggregate.csv")
    print(f"Copied aggregate -> {DATA_SOURCE_DIR / 'post_comment_aggregate.csv'}")

    if not GAP_FILE.exists():
        raise FileNotFoundError(f"Missing content gap file: {GAP_FILE}")
    shutil.copy2(GAP_FILE, DATA_SOURCE_DIR / "content_gap.csv")
    print(f"Copied content gap -> {DATA_SOURCE_DIR / 'content_gap.csv'}")


def _build_vector(env: dict, max_docs: int) -> None:
    if not APP_DATA_PIPELINE.exists():
        raise FileNotFoundError(f"Vector pipeline script not found: {APP_DATA_PIPELINE}")
    print("\n>>> Building vector store for app")
    subprocess.run(
        [sys.executable, str(APP_DATA_PIPELINE), "--force", "--max-docs", str(max_docs)],
        cwd=str(PROJECT_ROOT),
        env=env,
        check=True,
    )


def _prepare_env(args: argparse.Namespace) -> dict:
    env = os.environ.copy()
    provider = args.provider.strip().lower()
    env["LLM_PROVIDER"] = provider

    api_key = (args.api_key or "").strip()
    if args.require_api_key and not api_key:
        api_key = getpass.getpass(f"Input {provider} API key (hidden): ").strip()
    if args.require_api_key and not api_key:
        raise ValueError("API key is required for LLM stages.")

    if api_key:
        env["LLM_API_KEY"] = api_key
        if provider == "deepseek":
            env["DEEPSEEK_API_KEY"] = api_key
            env["LLM_BASE_URL"] = (args.api_base_url or "https://api.deepseek.com").strip()
            env["LLM_MODEL"] = (args.model or "deepseek-chat").strip()
        else:
            env["DASHSCOPE_API_KEY"] = api_key
            env["LLM_BASE_URL"] = (
                args.api_base_url or "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
            ).strip()
            env["LLM_MODEL"] = (args.model or "qwen-plus").strip()
    return env


def _run_internal_pipeline(env: dict) -> None:
    print("\n=== Internal Group_7 pipeline ===")
    for stage in INTERNAL_STAGES:
        _run_from_dir(SCRIPTS_DIR, stage, env)


def _run_extended_pipeline(env: dict) -> None:
    print("\n=== Extended local stages ===")
    for stage in EXTENDED_STAGES:
        _run_from_dir(SCRIPTS_DIR, stage, env)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified one-click pipeline: scrape + labeling + aggregation + gap + RAG vector build"
    )
    parser.add_argument("--provider", choices=["dashscope", "deepseek"], default="dashscope")
    parser.add_argument("--api-key", default="", help="Optional API key; if empty and required, prompts securely.")
    parser.add_argument("--api-base-url", default="", help="Optional base URL override.")
    parser.add_argument("--model", default="", help="Optional model override.")
    parser.add_argument("--max-docs", type=int, default=50000, help="Max docs for vector rebuild.")

    parser.add_argument("--run-scraper", action="store_true", help="Run crawler/scraper/reddit_phase1_scraper.py first.")
    parser.add_argument("--skip-internal", action="store_true", help="Skip Group_7 internal stages.")
    parser.add_argument("--run-extended", action="store_true", help="Run additional local stages under crawler/scripts/.")
    parser.add_argument("--skip-sync", action="store_true", help="Skip syncing outputs to data_sourse/.")
    parser.add_argument("--skip-vector", action="store_true", help="Skip app vector rebuild stage.")
    parser.add_argument(
        "--require-api-key",
        action="store_true",
        help="Require API key input/check before LLM-related stages.",
    )
    args = parser.parse_args()

    env = _prepare_env(args)

    if args.run_scraper:
        print("\n=== Scraper stage ===")
        _run_python(SCRAPER_SCRIPT, env=env, cwd=SCRAPER_SCRIPT.parent)

    if not args.skip_internal:
        _run_internal_pipeline(env)

    if args.run_extended:
        _run_extended_pipeline(env)

    if not args.skip_sync:
        print("\n=== Sync outputs to app data_sourse ===")
        _sync_outputs_to_app()

    if not args.skip_vector:
        _build_vector(env, max_docs=args.max_docs)

    print("\n✅ Unified pipeline completed.")


if __name__ == "__main__":
    main()
