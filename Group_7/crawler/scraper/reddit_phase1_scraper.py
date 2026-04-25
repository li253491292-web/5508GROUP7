"""
Phase 1 Reddit scraper with resumable collection, staged progress logs,
and basic cleaning/export.
"""

import json
import os
import random
import time
from datetime import datetime

import pandas as pd
import requests
from langdetect import DetectorFactory, detect
from langdetect.lang_detect_exception import LangDetectException


DetectorFactory.seed = 0


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SEEN_FILE = os.path.join(SCRIPT_DIR, "seen_post_ids.json")

SEARCH_QUERIES = [
    "TCM",
    "traditional Chinese medicine",
    "acupuncture",
    "wellness retreat",
    "TCM China",
]

TARGET_THREADS = 1200
MAX_PER_KEYWORD = 280
BATCH_SIZE = 30

REQUEST_TIMEOUT = 20
MAX_429_RETRIES = 8
MAX_NON_200_RETRIES = 4
MAX_REQUEST_EXCEPTIONS = 4
MAX_COMMENT_RETRIES = 3

SEARCH_REQUEST_SLEEP_RANGE = (3.5, 6.0)
COMMENT_REQUEST_SLEEP_RANGE = (1.0, 2.0)
POST_COOLDOWN_SLEEP_RANGE = (1.5, 3.0)
KEYWORD_COOLDOWN_SLEEP_RANGE = (6.0, 10.0)
ERROR_SLEEP_RANGE = (8.0, 12.0)

LOG_LEVEL = "summary"

POST_COLUMNS = [
    "post_id",
    "source_keyword",
    "subreddit",
    "title",
    "selftext",
    "url",
    "permalink",
    "created_utc",
    "score",
    "num_comments",
    "upvote_ratio",
]

COMMENT_COLUMNS = [
    "comment_id",
    "post_id",
    "source_keyword",
    "parent_id",
    "subreddit",
    "comment_body",
    "comment_score",
    "depth",
    "created_utc",
    "permalink",
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/134.0.0.0 Safari/537.36"
    )
}


def log_event(stage, message, **fields):
    """Print a structured progress line for major execution checkpoints."""
    if LOG_LEVEL == "off":
        return

    timestamp = datetime.now().strftime("%H:%M:%S")
    parts = [f"[{timestamp}]", f"[{stage}]", message]

    if fields:
        formatted_fields = []
        for key, value in fields.items():
            if value is None or value == "":
                continue
            formatted_fields.append(f"{key}={value}")
        if formatted_fields:
            parts.append("| " + ", ".join(formatted_fields))

    print(" ".join(parts))


def keyword_to_slug(keyword):
    """Convert a keyword into a filesystem-safe suffix."""
    cleaned = keyword.strip().lower()
    slug_chars = []
    previous_was_sep = False

    for char in cleaned:
        if char.isalnum():
            slug_chars.append(char)
            previous_was_sep = False
        else:
            if not previous_was_sep:
                slug_chars.append("_")
                previous_was_sep = True

    slug = "".join(slug_chars).strip("_")
    return slug or "keyword"


def get_keyword_file_paths(keyword):
    """Return all per-keyword raw/final output paths for the given keyword."""
    slug = keyword_to_slug(keyword)
    return {
        "slug": slug,
        "posts_raw": os.path.join(SCRIPT_DIR, f"posts_raw_{slug}.csv"),
        "comments_raw": os.path.join(SCRIPT_DIR, f"comments_raw_{slug}.csv"),
        "posts_final": os.path.join(SCRIPT_DIR, f"post_final_{slug}.csv"),
        "comments_final": os.path.join(SCRIPT_DIR, f"comments_final_{slug}.csv"),
    }


def sleep_with_jitter(seconds_range):
    """Sleep for a random amount of time inside the given range."""
    time.sleep(random.uniform(*seconds_range))


def save_seen_post_ids(seen_post_ids):
    """Persist collected post ids for resume support."""
    with open(SEEN_FILE, "w", encoding="utf-8") as file_obj:
        json.dump(sorted(seen_post_ids), file_obj, ensure_ascii=False)


def load_seen_post_ids():
    """Load previously seen post ids if the resume file exists."""
    if not os.path.exists(SEEN_FILE):
        log_event("resume", "No previous seen-post file found", seen_count=0)
        return set()

    with open(SEEN_FILE, "r", encoding="utf-8") as file_obj:
        seen_post_ids = set(json.load(file_obj))

    log_event("resume", "Loaded seen-post ids", seen_count=len(seen_post_ids), file=SEEN_FILE)
    return seen_post_ids


def append_rows_to_csv(path, rows, columns):
    """Append rows to CSV while writing the header only once."""
    if not rows:
        return 0

    pd.DataFrame(rows, columns=columns).to_csv(
        path,
        mode="a",
        header=not os.path.exists(path),
        index=False,
        encoding="utf-8-sig",
    )
    return len(rows)


def flush_batches(posts_batch, comments_batch, seen_post_ids, keyword):
    """Write the in-memory batches to disk and persist the resume file."""
    file_paths = get_keyword_file_paths(keyword)
    written_posts = append_rows_to_csv(file_paths["posts_raw"], posts_batch, POST_COLUMNS)
    written_comments = append_rows_to_csv(file_paths["comments_raw"], comments_batch, COMMENT_COLUMNS)
    posts_batch.clear()
    comments_batch.clear()
    save_seen_post_ids(seen_post_ids)
    return written_posts, written_comments


def is_english(text):
    """Best-effort English detection with lightweight handling for short text."""
    if not isinstance(text, str):
        return False

    cleaned = text.strip()
    if not cleaned:
        return False

    alpha_chars = [char for char in cleaned if char.isalpha()]
    if not alpha_chars:
        return False

    if len(cleaned) < 12:
        return all(char.isascii() for char in alpha_chars)

    try:
        return detect(cleaned) == "en"
    except (LangDetectException, TypeError, ValueError):
        return False
    except Exception:
        return False


def parse_comments(items, post_id, comments_batch, source_keyword, depth=0):
    """Recursively flatten a Reddit comment tree into comment rows."""
    for item in items:
        if not isinstance(item, dict):
            continue

        kind = item.get("kind")
        data = item.get("data")
        if not isinstance(data, dict):
            continue

        if kind == "more":
            continue

        body = data.get("body")
        if body and body not in ["[deleted]", "[removed]"]:
            comments_batch.append(
                {
                    "comment_id": data.get("id"),
                    "post_id": post_id,
                    "source_keyword": source_keyword,
                    "parent_id": data.get("parent_id"),
                    "subreddit": data.get("subreddit"),
                    "comment_body": body,
                    "comment_score": data.get("score", 0),
                    "depth": depth,
                    "created_utc": int(data.get("created_utc", 0)),
                    "permalink": data.get("permalink"),
                }
            )

        replies = data.get("replies")
        if (
            isinstance(replies, dict)
            and isinstance(replies.get("data"), dict)
            and isinstance(replies["data"].get("children"), list)
        ):
            parse_comments(
                replies["data"]["children"],
                post_id,
                comments_batch,
                source_keyword,
                depth + 1,
            )


def fetch_comments_for_post(session, post, comments_batch, source_keyword):
    """Fetch comments for one post with capped retries and explicit backoff."""
    permalink = post.get("permalink")
    post_id = post.get("id")
    declared_comments = post.get("num_comments", 0)
    if not permalink or not post_id:
        return

    log_event(
        "comments",
        "Starting comment fetch",
        post_id=post_id,
        declared_comments=declared_comments,
    )

    comment_url = f"https://old.reddit.com{permalink}.json"
    rate_limit_retries = 0
    non_200_retries = 0
    request_exceptions = 0
    before_count = len(comments_batch)

    while True:
        sleep_with_jitter(COMMENT_REQUEST_SLEEP_RANGE)

        try:
            response = session.get(comment_url, timeout=REQUEST_TIMEOUT)
        except requests.RequestException as exc:
            request_exceptions += 1
            log_event(
                "comments-error",
                "Comment request exception",
                post_id=post_id,
                retry=request_exceptions,
                max_retry=MAX_COMMENT_RETRIES,
                error=type(exc).__name__,
            )
            if request_exceptions >= MAX_COMMENT_RETRIES:
                log_event("comments-error", "Abandoning comment fetch after repeated exceptions", post_id=post_id)
                return
            sleep_with_jitter(ERROR_SLEEP_RANGE)
            continue

        if response.status_code == 429:
            rate_limit_retries += 1
            wait_seconds = min(15 * (2 ** (rate_limit_retries - 1)), 90)
            log_event(
                "comments-wait",
                "Comment request hit rate limit",
                post_id=post_id,
                retry=rate_limit_retries,
                wait_seconds=f"{wait_seconds:.0f}",
            )
            time.sleep(wait_seconds)
            if rate_limit_retries >= MAX_429_RETRIES:
                raise KeyboardInterrupt("Too many 429 responses while fetching comments.")
            continue

        if response.status_code != 200:
            non_200_retries += 1
            log_event(
                "comments-error",
                "Comment request returned non-200",
                post_id=post_id,
                status=response.status_code,
                retry=non_200_retries,
                max_retry=MAX_COMMENT_RETRIES,
            )
            if non_200_retries >= MAX_COMMENT_RETRIES:
                return
            sleep_with_jitter(ERROR_SLEEP_RANGE)
            continue

        try:
            payload = response.json()
        except ValueError as exc:
            log_event(
                "comments-error",
                "Comment JSON parse failed",
                post_id=post_id,
                error=type(exc).__name__,
            )
            return

        if len(payload) > 1 and isinstance(payload[1], dict):
            comment_listing = payload[1].get("data", {})
            comment_children = comment_listing.get("children", [])
            if isinstance(comment_children, list):
                parse_comments(comment_children, post_id, comments_batch, source_keyword)

        collected_now = len(comments_batch) - before_count
        log_event(
            "comments",
            "Completed comment fetch",
            post_id=post_id,
            collected_comments=collected_now,
        )
        return


def collect_posts_and_comments(session, seen_post_ids):
    """Main collection loop with pagination, retries, resume, and pacing."""
    posts_batch = []
    comments_batch = []
    batch_counter = 0
    total_collected = len(seen_post_ids)
    keyword_index = 0
    idle_keyword_runs = 0

    log_event(
        "collect",
        "Starting collection",
        target_threads=TARGET_THREADS,
        keywords=len(SEARCH_QUERIES),
        seen_count=len(seen_post_ids),
    )

    try:
        while total_collected < TARGET_THREADS:
            query = SEARCH_QUERIES[keyword_index % len(SEARCH_QUERIES)]
            keyword_paths = get_keyword_file_paths(query)
            log_event(
                "keyword",
                "Starting keyword scan",
                keyword=query,
                keyword_index=keyword_index % len(SEARCH_QUERIES) + 1,
                total_keywords=len(SEARCH_QUERIES),
                progress=f"{total_collected}/{TARGET_THREADS}",
                posts_raw_file=os.path.basename(keyword_paths["posts_raw"]),
                comments_raw_file=os.path.basename(keyword_paths["comments_raw"]),
            )

            keyword_new_posts = 0

            for sort in ["relevance", "top", "new", "hot"]:
                for time_filter in ["all", "year", "month"]:
                    if total_collected >= TARGET_THREADS or keyword_new_posts >= MAX_PER_KEYWORD:
                        break

                    after = None
                    page_number = 0
                    rate_limit_retries = 0
                    non_200_retries = 0
                    request_exceptions = 0

                    log_event(
                        "search-window",
                        "Entering search window",
                        keyword=query,
                        sort=sort,
                        time_filter=time_filter,
                    )

                    while True:
                        if total_collected >= TARGET_THREADS or keyword_new_posts >= MAX_PER_KEYWORD:
                            break

                        params = {
                            "q": query,
                            "sort": sort,
                            "t": time_filter,
                            "limit": 100,
                            "after": after,
                        }

                        log_event(
                            "search-page",
                            "Requesting search page",
                            keyword=query,
                            sort=sort,
                            time_filter=time_filter,
                            page=page_number + 1,
                            after=after or "START",
                        )

                        sleep_with_jitter(SEARCH_REQUEST_SLEEP_RANGE)

                        try:
                            response = session.get(
                                "https://old.reddit.com/search.json",
                                params=params,
                                timeout=REQUEST_TIMEOUT,
                            )
                        except requests.RequestException as exc:
                            request_exceptions += 1
                            log_event(
                                "search-error",
                                "Search request exception",
                                keyword=query,
                                sort=sort,
                                time_filter=time_filter,
                                page=page_number + 1,
                                retry=request_exceptions,
                                max_retry=MAX_REQUEST_EXCEPTIONS,
                                error=type(exc).__name__,
                            )
                            if request_exceptions >= MAX_REQUEST_EXCEPTIONS:
                                log_event(
                                    "search-window",
                                    "Leaving search window after repeated exceptions",
                                    keyword=query,
                                    sort=sort,
                                    time_filter=time_filter,
                                )
                                break
                            sleep_with_jitter(ERROR_SLEEP_RANGE)
                            continue

                        if response.status_code == 429:
                            rate_limit_retries += 1
                            wait_seconds = min(15 * (2 ** (rate_limit_retries - 1)), 90)
                            log_event(
                                "search-wait",
                                "Search request hit rate limit",
                                keyword=query,
                                sort=sort,
                                time_filter=time_filter,
                                page=page_number + 1,
                                retry=rate_limit_retries,
                                wait_seconds=f"{wait_seconds:.0f}",
                            )
                            time.sleep(wait_seconds)
                            if rate_limit_retries >= MAX_429_RETRIES:
                                raise KeyboardInterrupt("Too many 429 responses while searching.")
                            continue

                        if response.status_code != 200:
                            non_200_retries += 1
                            log_event(
                                "search-error",
                                "Search request returned non-200",
                                keyword=query,
                                sort=sort,
                                time_filter=time_filter,
                                page=page_number + 1,
                                status=response.status_code,
                                retry=non_200_retries,
                                max_retry=MAX_NON_200_RETRIES,
                            )
                            if non_200_retries >= MAX_NON_200_RETRIES:
                                log_event(
                                    "search-window",
                                    "Leaving search window after repeated non-200 responses",
                                    keyword=query,
                                    sort=sort,
                                    time_filter=time_filter,
                                )
                                break
                            sleep_with_jitter(ERROR_SLEEP_RANGE)
                            continue

                        rate_limit_retries = 0
                        non_200_retries = 0
                        request_exceptions = 0

                        try:
                            payload = response.json()
                        except ValueError as exc:
                            log_event(
                                "search-error",
                                "Search JSON parse failed",
                                keyword=query,
                                sort=sort,
                                time_filter=time_filter,
                                page=page_number + 1,
                                error=type(exc).__name__,
                            )
                            break

                        listing = payload.get("data", {})
                        children = listing.get("children", [])
                        if not children:
                            page_number += 1
                            log_event(
                                "search-page",
                                "Search page returned no children",
                                keyword=query,
                                sort=sort,
                                time_filter=time_filter,
                                page=page_number,
                            )
                            break

                        page_number += 1
                        page_new_posts = 0

                        for child in children:
                            if total_collected >= TARGET_THREADS or keyword_new_posts >= MAX_PER_KEYWORD:
                                break

                            post = child.get("data", {})
                            post_id = post.get("id")
                            if not post_id or post_id in seen_post_ids:
                                continue

                            seen_post_ids.add(post_id)
                            total_collected += 1
                            keyword_new_posts += 1
                            page_new_posts += 1

                            posts_batch.append(
                                {
                                    "post_id": post_id,
                                    "source_keyword": query,
                                    "subreddit": post.get("subreddit"),
                                    "title": post.get("title", ""),
                                    "selftext": post.get("selftext", ""),
                                    "url": post.get("url", ""),
                                    "permalink": post.get("permalink", ""),
                                    "created_utc": int(post.get("created_utc", 0)),
                                    "score": post.get("score", 0),
                                    "num_comments": post.get("num_comments", 0),
                                    "upvote_ratio": post.get("upvote_ratio"),
                                }
                            )

                            fetch_comments_for_post(session, post, comments_batch, query)

                            batch_counter += 1
                            if batch_counter % BATCH_SIZE == 0:
                                written_posts, written_comments = flush_batches(
                                    posts_batch,
                                    comments_batch,
                                    seen_post_ids,
                                    query,
                                )
                                log_event(
                                    "flush",
                                    "Flushed batch to disk",
                                    keyword=query,
                                    written_posts=written_posts,
                                    written_comments=written_comments,
                                    batch_size=BATCH_SIZE,
                                    progress=f"{total_collected}/{TARGET_THREADS}",
                                    seen_count=len(seen_post_ids),
                                    posts_raw_file=os.path.basename(keyword_paths["posts_raw"]),
                                    comments_raw_file=os.path.basename(keyword_paths["comments_raw"]),
                                )

                            sleep_with_jitter(POST_COOLDOWN_SLEEP_RANGE)

                        after = listing.get("after")
                        log_event(
                            "search-page",
                            "Completed search page",
                            keyword=query,
                            sort=sort,
                            time_filter=time_filter,
                            page=page_number,
                            returned_children=len(children),
                            new_posts=page_new_posts,
                            total_collected=total_collected,
                            has_after=bool(after),
                        )

                        if not after:
                            break

                    if total_collected >= TARGET_THREADS or keyword_new_posts >= MAX_PER_KEYWORD:
                        break

            if keyword_new_posts == 0:
                idle_keyword_runs += 1
            else:
                idle_keyword_runs = 0

            log_event(
                "keyword",
                "Finished keyword scan",
                keyword=query,
                keyword_new_posts=keyword_new_posts,
                total_collected=total_collected,
                idle_keyword_runs=idle_keyword_runs,
            )

            if posts_batch or comments_batch:
                written_posts, written_comments = flush_batches(
                    posts_batch,
                    comments_batch,
                    seen_post_ids,
                    query,
                )
                log_event(
                    "flush",
                    "Flushed remaining keyword batch",
                    keyword=query,
                    written_posts=written_posts,
                    written_comments=written_comments,
                    progress=f"{total_collected}/{TARGET_THREADS}",
                    seen_count=len(seen_post_ids),
                    posts_raw_file=os.path.basename(keyword_paths["posts_raw"]),
                    comments_raw_file=os.path.basename(keyword_paths["comments_raw"]),
                )

            if idle_keyword_runs >= len(SEARCH_QUERIES):
                log_event(
                    "collect",
                    "Stopping early because a full keyword cycle found no new posts",
                    idle_keyword_runs=idle_keyword_runs,
                    total_keywords=len(SEARCH_QUERIES),
                )
                break

            keyword_index += 1

            if total_collected < TARGET_THREADS:
                sleep_with_jitter(KEYWORD_COOLDOWN_SLEEP_RANGE)
    finally:
        if posts_batch or comments_batch:
            fallback_keyword = SEARCH_QUERIES[keyword_index % len(SEARCH_QUERIES)]
            keyword_paths = get_keyword_file_paths(fallback_keyword)
            written_posts, written_comments = flush_batches(
                posts_batch,
                comments_batch,
                seen_post_ids,
                fallback_keyword,
            )
            log_event(
                "flush",
                "Final flush completed",
                keyword=fallback_keyword,
                written_posts=written_posts,
                written_comments=written_comments,
                seen_count=len(seen_post_ids),
                posts_raw_file=os.path.basename(keyword_paths["posts_raw"]),
                comments_raw_file=os.path.basename(keyword_paths["comments_raw"]),
            )
        log_event("collect", "Collection finished", seen_count=len(seen_post_ids))


def load_csv_or_empty(path, columns):
    """Load a CSV if present, otherwise return an empty frame with known columns."""
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame(columns=columns)


def clean_posts(posts_raw):
    """Apply post-level filters and de-duplication."""
    if posts_raw.empty:
        log_event("clean-posts", "No raw post rows found", raw_posts=0)
        return pd.DataFrame(columns=POST_COLUMNS)

    posts = posts_raw.copy()
    for column in POST_COLUMNS:
        if column not in posts.columns:
            posts[column] = None

    log_event("clean-posts", "Loaded raw posts", raw_posts=len(posts))

    posts["title"] = posts["title"].fillna("").astype(str)
    posts["selftext"] = posts["selftext"].fillna("").astype(str)
    posts["score"] = pd.to_numeric(posts["score"], errors="coerce").fillna(0)
    posts["num_comments"] = pd.to_numeric(posts["num_comments"], errors="coerce").fillna(0)

    before_count = len(posts)
    posts = posts[(posts["score"] + posts["num_comments"]) >= 10]
    log_event("clean-posts", "Applied engagement filter", before=before_count, after=len(posts))

    before_count = len(posts)
    posts = posts[
        ~posts["title"].str.strip().isin(["[deleted]", "[removed]"])
        & ~(posts["selftext"].str.strip() == "[removed]")
    ]
    log_event("clean-posts", "Removed deleted and removed posts", before=before_count, after=len(posts))

    before_count = len(posts)
    posts = posts.drop_duplicates(subset=["title", "selftext"], keep="first")
    log_event("clean-posts", "Dropped duplicate post bodies", before=before_count, after=len(posts))

    before_count = len(posts)
    combined_text = (posts["title"] + " " + posts["selftext"]).str.strip()
    posts = posts[combined_text.apply(is_english)]
    log_event("clean-posts", "Applied English-language filter", before=before_count, after=len(posts))

    return posts


def clean_comments(comments_raw, qualified_post_ids):
    """Apply comment-level filters and de-duplication."""
    if comments_raw.empty:
        log_event("clean-comments", "No raw comment rows found", raw_comments=0)
        return pd.DataFrame(columns=COMMENT_COLUMNS)

    comments = comments_raw.copy()
    for column in COMMENT_COLUMNS:
        if column not in comments.columns:
            comments[column] = None

    comments["comment_body"] = comments["comment_body"].fillna("").astype(str)
    log_event(
        "clean-comments",
        "Loaded raw comments",
        raw_comments=len(comments),
        qualified_posts=len(qualified_post_ids),
    )

    before_count = len(comments)
    comments = comments[comments["post_id"].isin(qualified_post_ids)]
    log_event("clean-comments", "Kept comments from qualified posts", before=before_count, after=len(comments))

    before_count = len(comments)
    comments = comments[
        (comments["comment_body"] != "[deleted]")
        & (comments["comment_body"] != "[removed]")
    ]
    log_event("clean-comments", "Removed deleted and removed comments", before=before_count, after=len(comments))

    before_count = len(comments)
    comments = comments[comments["comment_body"].apply(is_english)]
    log_event("clean-comments", "Applied English-language filter", before=before_count, after=len(comments))

    before_count = len(comments)
    comments = comments.drop_duplicates(subset=["comment_id"])
    log_event("clean-comments", "Dropped duplicate comments", before=before_count, after=len(comments))

    return comments


def export_clean_files():
    """Run the post/comment cleaning phase and write final CSVs."""
    for keyword in SEARCH_QUERIES:
        file_paths = get_keyword_file_paths(keyword)
        posts_raw = load_csv_or_empty(file_paths["posts_raw"], POST_COLUMNS)
        comments_raw = load_csv_or_empty(file_paths["comments_raw"], COMMENT_COLUMNS)

        log_event(
            "clean",
            "Starting cleaning phase for keyword",
            keyword=keyword,
            raw_posts=len(posts_raw),
            raw_comments=len(comments_raw),
            posts_raw_file=os.path.basename(file_paths["posts_raw"]),
            comments_raw_file=os.path.basename(file_paths["comments_raw"]),
        )

        posts_final = clean_posts(posts_raw)
        qualified_post_ids = set(posts_final["post_id"]) if "post_id" in posts_final.columns else set()
        comments_final = clean_comments(comments_raw, qualified_post_ids)

        posts_final.to_csv(file_paths["posts_final"], index=False, encoding="utf-8-sig")
        comments_final.to_csv(file_paths["comments_final"], index=False, encoding="utf-8-sig")

        log_event(
            "clean",
            "Wrote final exports for keyword",
            keyword=keyword,
            final_posts=len(posts_final),
            final_comments=len(comments_final),
            posts_file=os.path.basename(file_paths["posts_final"]),
            comments_file=os.path.basename(file_paths["comments_final"]),
        )


def main():
    """Entry point."""
    session = requests.Session()
    session.headers.update(HEADERS)

    seen_post_ids = load_seen_post_ids()

    try:
        collect_posts_and_comments(session, seen_post_ids)
    except KeyboardInterrupt:
        log_event("collect", "Collection interrupted, saving progress before exit")
        save_seen_post_ids(seen_post_ids)
    finally:
        export_clean_files()


if __name__ == "__main__":
    main()
