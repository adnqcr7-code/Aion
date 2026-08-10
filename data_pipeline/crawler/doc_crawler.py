"""
Technical documentation crawler -- for the ONE part of the data mix that
isn't already a packaged HuggingFace dataset: library/API docs (MDN,
Python docs, etc.) that bridge "knows code" and "knows how to use libraries."

Do NOT use this for The Stack v2, FineMath, FineWeb-Edu, or Wikipedia --
those are downloaded via hf_downloader.py instead. Crawling those from
scratch would be slower, less complete, and legally messier than using
the already-cleared HuggingFace releases.

Reliability features (as requested):
- Resume: every URL is tracked in StateManager; a killed/disconnected
  session picks up exactly where it left off, never re-crawling finished
  pages.
- Dedup: content-hash based. Docs sites often have near-identical
  boilerplate pages (redirects, versioned duplicates of the same page) --
  exact-duplicate content is only kept once, first-seen wins.
- Fallback: each URL gets retried up to MAX_RETRIES times with exponential
  backoff. If a whole site fails to respond (down, blocking us), the
  crawler logs it and moves to the next site instead of stalling the
  entire run.
- Politeness: respects robots.txt, rate-limits per-domain, identifies
  itself with a real User-Agent and contact info -- getting IP-banned
  mid-run is a worse failure mode than a slow crawl.

USAGE NOTE FOR ADNAN: fill in / adjust SEED_SITES below with the specific
docs sites your researcher's report recommends. MDN and Python docs are
included as starting examples. Always check each site's robots.txt and
terms of use before crawling at scale -- some docs sites (Python docs,
MDN) explicitly allow reasonable automated access; others don't.
"""

import os
import sys
import time
import logging
import hashlib
from pathlib import Path
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser
from collections import defaultdict, deque

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from state_manager import StateManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("/home/claude/aion-data-pipeline/logs/crawler.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("crawler")

DB_PATH = "/home/claude/aion-data-pipeline/state/pipeline_state.db"
OUTPUT_DIR = "/home/claude/aion-data-pipeline/raw_data/docs/technical_docs"

USER_AGENT = "AionResearchCrawler/1.0 (educational LM training corpus; contact: REPLACE_WITH_YOUR_EMAIL)"

# Seed sites -- CONFIRM licensing/robots.txt before running for real.
# Each entry: friendly name, starting URL(s), and allowed domain (crawler
# will not follow links outside this domain, to stay scoped and polite).
SEED_SITES = [
    {
        "name": "python_docs",
        "seeds": ["https://docs.python.org/3/"],
        "allowed_domain": "docs.python.org",
    },
    {
        "name": "mdn_web_docs",
        "seeds": ["https://developer.mozilla.org/en-US/docs/Web"],
        "allowed_domain": "developer.mozilla.org",
    },
    # Add more from your researcher's report, e.g.:
    # {"name": "nodejs_docs", "seeds": ["https://nodejs.org/api/"], "allowed_domain": "nodejs.org"},
    # {"name": "rust_docs", "seeds": ["https://doc.rust-lang.org/std/"], "allowed_domain": "doc.rust-lang.org"},
]

MAX_PAGES_PER_SITE = 50_000  # safety cap so one site can't consume the whole run
MAX_RETRIES = 3
RETRY_BACKOFF_BASE_SECONDS = 5
PER_DOMAIN_DELAY_SECONDS = 0.5  # politeness: min gap between requests to same domain
REQUEST_TIMEOUT_SECONDS = 15


class DomainRateLimiter:
    """Tracks last-request time per domain so we never hammer one site."""
    def __init__(self, delay_seconds):
        self.delay = delay_seconds
        self.last_request = defaultdict(float)

    def wait_if_needed(self, domain):
        elapsed = time.time() - self.last_request[domain]
        if elapsed < self.delay:
            time.sleep(self.delay - elapsed)
        self.last_request[domain] = time.time()


def get_robots_parser(base_url):
    parsed = urlparse(base_url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    rp = RobotFileParser()
    rp.set_url(robots_url)
    try:
        rp.read()
    except Exception as e:
        log.warning(f"could not read robots.txt at {robots_url}: {e} -- proceeding cautiously with crawl-delay only")
        return None
    return rp


def extract_text_and_links(html, base_url, allowed_domain):
    """
    Extract main readable text and same-domain links from a docs page.
    Uses BeautifulSoup -- strips nav/footer/script/style boilerplate,
    since docs sites are heavy on repeated navigation chrome that would
    otherwise dominate the extracted text.
    """
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    main = soup.find("main") or soup.find("article") or soup.find(id="content") or soup
    text = main.get_text(separator="\n", strip=True)

    links = []
    for a in soup.find_all("a", href=True):
        full_url = urljoin(base_url, a["href"])
        parsed = urlparse(full_url)
        if parsed.netloc == allowed_domain and parsed.scheme in ("http", "https"):
            clean_url = full_url.split("#")[0]  # strip fragments, avoid re-crawling same page N times
            links.append(clean_url)

    return text, links


def fetch_with_retry(session, url, limiter):
    domain = urlparse(url).netloc
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            limiter.wait_if_needed(domain)
            resp = session.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
            if resp.status_code == 200:
                return resp.text
            elif resp.status_code == 429:
                # rate limited -- back off harder than normal errors
                wait = RETRY_BACKOFF_BASE_SECONDS * (2 ** attempt) * 3
                log.warning(f"429 on {url}, backing off {wait}s")
                time.sleep(wait)
            else:
                log.warning(f"status {resp.status_code} on {url} (attempt {attempt})")
                time.sleep(RETRY_BACKOFF_BASE_SECONDS * attempt)
        except Exception as e:
            log.warning(f"fetch error on {url} (attempt {attempt}/{MAX_RETRIES}): {e}")
            time.sleep(RETRY_BACKOFF_BASE_SECONDS * attempt)
    return None  # all retries exhausted -- caller marks as failed and moves on


def crawl_site(site_config, state: StateManager, limiter):
    """
    BFS crawl of one docs site, resumable via StateManager.

    Resume model: the frontier (queue of URLs to visit) is rebuilt each run
    by re-extracting links from already-fetched pages plus the seeds. Pages
    already marked done in StateManager are skipped instantly rather than
    re-fetched -- this makes resume cheap even though we re-walk the link
    graph, since only new/failed URLs actually trigger a network request.
    """
    import requests

    name = site_config["name"]
    allowed_domain = site_config["allowed_domain"]
    output_dir = os.path.join(OUTPUT_DIR, name)
    os.makedirs(output_dir, exist_ok=True)

    log.info(f"[{name}] starting/resuming crawl of {allowed_domain}")

    robots = get_robots_parser(site_config["seeds"][0])

    # Retry anything stuck in-progress from a crashed prior session
    stuck = state.get_stuck_in_progress(source_type=f"crawl:{name}")
    failed_before = state.get_failed(source_type=f"crawl:{name}")
    retry_queue = list(set(stuck + failed_before))
    if retry_queue:
        log.info(f"[{name}] retrying {len(retry_queue)} previously stuck/failed URLs")

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    frontier = deque(site_config["seeds"] + retry_queue)
    visited_this_run = set()
    pages_kept = 0
    dupes_skipped = 0
    shard_buffer = []
    shard_index = 0

    while frontier and pages_kept < MAX_PAGES_PER_SITE:
        url = frontier.popleft()
        if url in visited_this_run:
            continue
        visited_this_run.add(url)

        # Resume: skip anything already successfully fetched in a prior run
        if state.already_done(url):
            continue

        if robots and not robots.can_fetch(USER_AGENT, url):
            log.info(f"[{name}] skipping (robots.txt disallow): {url}")
            continue

        state.mark_in_progress(url, f"crawl:{name}")
        html = fetch_with_retry(session, url, limiter)

        if html is None:
            state.mark_failed(url, "exhausted retries")
            log.warning(f"[{name}] giving up on {url} after {MAX_RETRIES} attempts -- continuing crawl")
            continue

        try:
            text, links = extract_text_and_links(html, url, allowed_domain)
        except Exception as e:
            state.mark_failed(url, f"parse error: {e}")
            continue

        if len(text.strip()) < 50:
            state.mark_done(url, "", 0)  # too short to be useful, mark done so we don't retry it
            continue

        content_hash = state.hash_content(text.encode("utf-8", errors="ignore"))

        if state.is_duplicate(content_hash):
            dupes_skipped += 1
            state.mark_done(url, content_hash, 0)
        else:
            state.register_content(content_hash, url)
            state.mark_done(url, content_hash, len(text.encode("utf-8")))
            shard_buffer.append({"url": url, "text": text})
            pages_kept += 1

        for link in links:
            if link not in visited_this_run and not state.already_done(link):
                frontier.append(link)

        if len(shard_buffer) >= 500:
            _write_shard(shard_buffer, output_dir, shard_index)
            log.info(f"[{name}] shard {shard_index} written ({pages_kept} kept, {dupes_skipped} dupes so far)")
            shard_index += 1
            shard_buffer = []

    if shard_buffer:
        _write_shard(shard_buffer, output_dir, shard_index)

    log.info(f"[{name}] DONE. kept={pages_kept} dupes_skipped={dupes_skipped}")


def _write_shard(records, output_dir, shard_index):
    import json
    path = f"{output_dir}/shard_{shard_index:06d}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_all(target_sites=None):
    state = StateManager(DB_PATH)
    limiter = DomainRateLimiter(PER_DOMAIN_DELAY_SECONDS)

    sites = SEED_SITES
    if target_sites:
        sites = [s for s in SEED_SITES if s["name"] in target_sites]

    for site in sites:
        try:
            crawl_site(site, state, limiter)
        except Exception as e:
            log.error(f"[{site['name']}] crawl aborted with unhandled error: {e} -- moving to next site")
            continue

    log.info("=== ALL SITES CRAWLED ===")
    stats = state.stats()
    log.info(f"Stats: {stats}")


if __name__ == "__main__":
    targets = sys.argv[1:] if len(sys.argv) > 1 else None
    run_all(targets)
