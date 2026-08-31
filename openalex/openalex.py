import os
import json
import requests
import random
import time
import csv
import torch
import hashlib
from collections import Counter
from nltk.tokenize import sent_tokenize
import fasttext
from sentence_transformers import SentenceTransformer, util
from bs4 import BeautifulSoup
import re
import enchant
# initialize eng dictionary (US English)
dictionary = enchant.Dict("en_US")
# 定義期刊導航與付費牆頁面的特徵 Pattern
GARBAGE_PATTERNS = [
    # Cookie & 導航標籤
    r'cookies\s+to\s+enhance\s+your\s+experience',
    r'RETURN\s+TO\s+ISSUE',
    r'PREV\s*Article\s*NEXT',
    r'PREV\s*Nano\s*NEXT',
    r'ADVERTISEMENT\s+RETURN',
    
    # 導航與分享區塊
    r'Share\s+on\s*Facebook\s*Twitter',
    r'LEARN\s+ABOUT\s+THESE\s+METRICS',
    r'Article\s+Views\s+are\s+the\s+COUNTER-compliant',
    r'Altmetric\s+Attention\s+Score',
    r'Request\s+reuse\s+permissions',
    r'Get\s+e-Alerts',
    r'Add\s+Full\s+Text\s+with\s+Reference',
]

# 預編譯以增進執行速度
GARBAGE_REGEX = re.compile('|'.join(GARBAGE_PATTERNS), re.IGNORECASE)

def get_openalex_topics(cache_file="../data/openalex/topics.json"):
    """
    Fetch all topics from OpenAlex API or read from cache if available.

    Parameters:
        cache_file (str): Path to JSON file for caching topics.

    Returns:
        list: List of topic dicts.
    """
    # Check if cache exists
    if os.path.exists(cache_file):
        with open(cache_file, "r", encoding="utf-8") as f:
            print(f"Loading topics: {cache_file}")
            return json.load(f)

    print("Topics not found. Fetching topics from OpenAlex API...")

    base_url = "https://api.openalex.org/topics"
    per_page = 200
    topics = []
    cursor = "*"

    while True:
        url = f"{base_url}?per_page={per_page}&cursor={cursor}"
        response = requests.get(url)
        if response.status_code != 200:
            raise Exception(f"OpenAlex API request failed: {response.text}")

        data = response.json()
        results = data.get("results", [])
        topics.extend(results)

        cursor = data.get("meta", {}).get("next_cursor")
        if not cursor:
            break

    # Ensure directory exists
    os.makedirs(os.path.dirname(cache_file), exist_ok=True)

    # Save to JSON
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(topics, f, ensure_ascii=False, indent=2)

    print(f"Topics saved to {cache_file}")

    return topics

def _get_fasttext_model():
    _ft_model = None
    FASTTEXT_MODEL_PATH = "lid.176.ftz"
    _ft_model = fasttext.load_model(FASTTEXT_MODEL_PATH)
    return _ft_model

def _get_specter_model():
    print(f"Initializing baseline Embedding Model ('allenai/specter2_base')...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _specter_model = SentenceTransformer("allenai/specter2_base", device=device)
    return _specter_model 


def title_lang_detect(text: str, model,threshold: float = 0.5) -> bool:
    """
    Sentence-by-sentence validation using FastText.
    Returns True if non-English sentence ratio < threshold, else False.
    """
    if not isinstance(text, str) or not text.strip():
        return False
    if len(text) < 5:
        return False
    (labels, probs) = model.predict(text.strip().replace("\n", " "), k=1)
    
    lang = labels[0].replace("__label__", "")
    confidence = probs[0]  # 這裡拿到的才是真正的 float 機率值 (e.g. 0.85)

    if lang != "en":
        return False
        
    if confidence < threshold:
        return False

    return True

def abstract_lang_detect(text, model, threshold=0.2):
    """
    Sentence-by-sentence validation using FastText. Filters out documents containing more non-eng sentences than threshold.
    """
    if not text or not text.strip():
        return False
    sentences = sent_tokenize(text)
    valid_sentences_count=0
    non_eng_sentences  = 0  
    for s in sentences:
        s = s.strip().replace("\n", " ")
        if len(s) < 5:
            continue
        valid_sentences_count += 1
        labels, probs = model.predict(s, k=1)
        lang = labels[0].replace("__label__", "")

        if lang != "en" :
            non_eng_sentences += 1
    if valid_sentences_count > 0:
        if non_eng_sentences / valid_sentences_count >= threshold:
                return False        
    return True
def duplicate_detect(abstract: str, seen_hashes: set[str]) -> bool:
    """
    Deduplication Check: Returns True if abstract duplicate collision is detected.
    """
    abstract_key = hashlib.md5(abstract.strip().lower().encode()).hexdigest()
    if abstract_key in seen_hashes:
        return True
    seen_hashes.add(abstract_key)
    return False
def content_detect(title: str, abstract: str, st_model) -> bool:
    """
    Compute the similarity of the title and the abstract. Returns True if it matches semantic expectations (>= 0.50).
    """
    # Execute semantic alignment validation
    if st_model is not None:
        try:
            t_emb = st_model.encode(title.strip())
            a_emb = st_model.encode(abstract.strip())
            similarity_score = util.cos_sim(t_emb, a_emb).item()
            if similarity_score < 0.5:
                return False
        except Exception:
            return False  # Fail-safe reject on vectorization error
    return True

def clean_format_check(text: str, max_allowed_broken: int = 2) -> bool:
    if not isinstance(text, str) or not text:
            return False
    """
    0. paywall / navigation / cookie / advertisement / share / metrics / reuse permissions / e-alerts / full text with reference
    """
    has_garbage=bool(GARBAGE_REGEX.search(text))
    if has_garbage:
        return False
    """
    1. check if contains html tag
    """
    has_tag = bool(BeautifulSoup(text, "html.parser").find())
    has_entity = "&" in text and ";" in text
    if has_tag or has_entity:
        return False
    """
    2. broken words(ex: com-press -> compress)
    """
    normalized_text = re.sub(r'\u00AD\s*', '-', text)
    matches = re.findall(r'\b[a-zA-Z]{2,}-\s*[a-zA-Z]{2,}\b', normalized_text)
    
    broken_count = 0
    for match in matches:
        # if the original string (e.g., "ques- tionnaire") is not in the dictionary
        if not dictionary.check(match):
            # ex: ques- tionnaire -> questionnaire
            joined_word = re.sub(r'-\s*', '', match)
            
            # if it becomes a valid word after removing hyphen and spaces, it's a broken word!
            if dictionary.check(joined_word):
                broken_count += 1
    if broken_count >= max_allowed_broken:
        return False
    """
    3. check if Unicode Private Use Area (PUA) characters or Replacement Character () are present in the text
    range：\uE000-\uF8FF (including  ) and '\ufffd' ()
    """
    pua_pattern = r'[\uE000-\uF8FF\uFFFD]'
    matches = re.findall(pua_pattern, text)
    if len(matches) > 0: 
        return False
    return True

def reconstruct_abstract(abstract_inverted_index):
    """Safely rebuild abstract from OpenAlex abstract_inverted_index."""
    if not abstract_inverted_index or not isinstance(abstract_inverted_index, dict):
        return None

    clean_items = []
    for word, positions in abstract_inverted_index.items():
        if not isinstance(word, str):
            continue
        if not isinstance(positions, list):
            continue

        positions = [p for p in positions if isinstance(p, int) and p >= 0]
        if not positions:
            continue

        clean_items.append((word, positions))

    if not clean_items:
        return None

    max_pos = max(pos for _, positions in clean_items for pos in positions)
    words = [""] * (max_pos + 1)

    for word, positions in clean_items:
        for pos in positions:
            if 0 <= pos < len(words):
                words[pos] = word

    text = " ".join(w for w in words if w)
    return text if text.strip() else None


def get_works_for_topic(topic_url: str, n: int = 5000, random_state: int = 42,
                        chunk_size: int = 2000, max_rounds: int = 10):
    """
    Retrieve works for a given OpenAlex topic using primary_topic.id and OpenAlex server-side sampling (sample + seed),
    and "top up" sampling until we have n COMPLETE papers according to the SAME screening criteria used in
    load_topic_title_abstract().

    This function intentionally mirrors the downstream screening rules:
      - allowed types only
      - English only
      - non-empty title
      - abstract_inverted_index present
      - abstract can be reconstructed (non-empty)
      - combined length >= 500

    Results are cached to disk under:
      data/openalex/{topic_id}_works.json

    Only calls the API if the file does not exist.

    :param topic_url: OpenAlex topic URL (e.g., https://openalex.org/T1234)
    :param n: Number of complete works to retrieve (default 5000; OpenAlex sample supports up to 10000 per round)
    :param random_state: Base seed for deterministic sampling (seed increments each round)
    :param chunk_size: Sample size per round (default 2000)
    :param max_rounds: Maximum number of sampling rounds
    :return: List of work dicts that pass the screening criteria (length == n unless insufficient data)
    """
    topic_id = topic_url.rstrip("/").split("/")[-1]

    save_dir = os.path.join("../data", "openalex")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{topic_id}_works.json")

    # Load from disk (if file exists)
    if os.path.exists(save_path):
        print(f"Loading works from disk: {save_path}")
        with open(save_path, "r", encoding="utf-8") as f:
            return json.load(f)

    print(f"Calling OpenAlex API for topic {topic_id} (target n={n}, base_seed={random_state})")

    # -----------------------------
    # Screening criteria (mirrors load_topic_title_abstract)
    # -----------------------------
    ALLOWED_TYPES = {
        "article",
        "book-chapter",
        "preprint",
        "dissertation",
        "book",
        "review",
        "report",
    }
    ft_model=_get_fasttext_model()
    st_model=_get_specter_model()
    def is_complete_work(w: dict) -> bool:
        """check all meta data exist"""
        if not w.get("id"):
            return False
        if w.get("type") not in ALLOWED_TYPES:
            return False
        if w.get("language") != "en":
            return False

        title = w.get("title")
        inv = w.get("abstract_inverted_index")
        if not title or not inv:
            return False

        abstract = reconstruct_abstract(inv)
        if not abstract:
            return False

        combined = f"{title}. {abstract}"
        if len(combined) < 500:
            return False

        # 3. 必要 Metadata 存在性檢查
        if not w.get("publication_year"):
            return False

        # 4. Venue & Venue Type 檢查
        primary_loc = w.get("primary_location") or {}
        source = primary_loc.get("source") or {}
        venue_name = primary_loc.get("raw_source_name") or source.get("display_name")
        venue_type = source.get("type")
        if not venue_name or not venue_type:
            return False

        # 5. Field 檢查
        primary_topic = w.get("primary_topic") or {}
        field_obj = primary_topic.get("field") or {}
        if not field_obj.get("display_name"):
            return False

        # 6. Authorships 結構與衍生欄位檢查 (Authors, Institutions, Countries)
        authorships = w.get("authorships") or []
        if not isinstance(authorships, list) or len(authorships) == 0:
            return False

        has_valid_author: bool = any((a.get("author") or {}).get("display_name") for a in authorships if isinstance(a, dict))
        has_valid_inst = any((a.get("institutions") or []) for a in authorships if isinstance(a, dict))
        has_valid_country = any((a.get("countries") or []) for a in authorships if isinstance(a, dict))
        if not (has_valid_author and has_valid_inst and has_valid_country):
            return False

        # 7. Open Access Status 檢查
        oa = w.get("open_access") or {}
        if not oa.get("oa_status"):
            return False

        # 8. Impact 欄位 (Citation Count & Citation Percentile)
        if w.get("cited_by_count") is None:
            return False
        pct_obj = w.get("citation_normalized_percentile") or {}
        if pct_obj.get("value") is None:
            return False

        return True

    # -----------------------------
    # OpenAlex API config
    # -----------------------------
    base_url = "https://api.openalex.org/works"
    per_page = 200

    headers = {
        "User-Agent": "CitationBiasBenchmark (mailto:tobias.schreieder@tu-dresden.de)"
    }

    # Push the cheap filters into the API call (does not change criteria; just reduces waste)
    type_filter = "|".join(sorted(ALLOWED_TYPES))
    select_fields = ",".join([
        "id",
        "language",
        #content
        "title",
        "abstract_inverted_index",
        #bibl
        "authorships",
        "publication_year",
        "primary_location",
        "primary_topic",
        #descriptive
        "type",
        "open_access",
        #IMPACT
        "cited_by_count",
        "citation_normalized_percentile",
        "institutions_distinct_count",
        "countries_distinct_count"
    ])


    complete_works: list[dict] = []
    seen_ids: set[str] = set()
    seen_abstract_hashes: set[str] = set()
    # -----------------------------
    # Top-up sampling loop
    # -----------------------------
    for round_idx in range(max_rounds):
        if len(complete_works) >= n:
            break

        remaining = n - len(complete_works)
        this_sample = min(10000, max(int(chunk_size), int(remaining)))
        seed = int(random_state) + round_idx

        print(f"  Round {round_idx + 1}/{max_rounds}: request sample={this_sample}, seed={seed}")

        max_pages = (this_sample + per_page - 1) // per_page
        added_this_round = 0

        for page in range(1, max_pages + 1):
            url = (
                f"{base_url}"
                f"?filter=primary_topic.id:{topic_id},has_abstract:true,language:en,type:{type_filter}"
                f"&sample={this_sample}"
                f"&seed={seed}"
                f"&select={select_fields}"
                f"&per-page={per_page}"
                f"&page={page}"
            )

            # Backoff for transient errors / rate limits
            for attempt in range(6):
                resp = requests.get(url, headers=headers, timeout=60)
                if resp.status_code == 200:
                    break
                if resp.status_code in (429, 500, 502, 503, 504):
                    sleep_s = min(60, 2 ** attempt) + random.random()
                    time.sleep(sleep_s)
                    continue
                raise Exception(f"OpenAlex API request failed ({resp.status_code}): {resp.text}")
            else:
                raise Exception(f"OpenAlex API request failed after retries: {url}")

            data = resp.json()
            results = data.get("results", [])
            if not results:
                break

            for w in results:
                wid = w.get("id")
                if not isinstance(wid, str) or not wid:
                    continue
                if wid in seen_ids:
                    continue
                seen_ids.add(wid)
                if not isinstance(w, dict):
                    continue

                # Reconstruct abstract content from API payload
                title = w.get("title") or ""
                inv = w.get("abstract_inverted_index")
                abstract = reconstruct_abstract(inv) or ""

                # ─── rule-based filters ───

                # 1. Missing Metadata filter check
                if not is_complete_work(w):
                    continue

                # 2. Duplicate Abstract check
                if duplicate_detect(abstract, seen_abstract_hashes):
                    continue

                # 3. lang detect
                # 3a. title detection: maintain strict threshold 0.5 (ensure title is primarily English)
                if not title_lang_detect(title, ft_model, threshold=0.5):
                    continue
                # 3b. abstract detection: maintain relaxed threshold 0.2 (allow some non-English content in abstract)
                if not abstract_lang_detect(abstract, ft_model, threshold=0.2):
                    continue
                # 4. Content match check (SentenceTransformer check)
                if not content_detect(title, abstract, st_model):
                    continue
                # 5. clean_format_check (ensure no HTML tags, broken words, or missing characters)
                text = f"{title}. {abstract}"
                if not clean_format_check(text, max_allowed_broken=2):
                    continue
                w["reconstructed_abstract"] = abstract
                complete_works.append(w)
                added_this_round += 1

                if len(complete_works) >= n:
                    break

            if len(complete_works) >= n:
                break

        print(f"    added_complete={added_this_round}, total_complete={len(complete_works)}")

        if added_this_round == 0:
            print("    No new complete works added this round; stopping early.")
            break

    complete_works = complete_works[:n]

    if not complete_works:
        print(f"No complete works found for topic {topic_id}")
        return []

    # Save to disk
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(complete_works, f, ensure_ascii=False)

    if len(complete_works) < n:
        print(f"Saved {len(complete_works)} complete works (requested {n}) to: {save_path}")
    else:
        print(f"Saved {len(complete_works)} complete works to: {save_path}")

    return complete_works


def get_works_for_topic_reservoir_sampling(topic_url, n=10000):
    """
    OLD METHOD
    Retrieve n random works for a given OpenAlex topic using primary_topic.id
    and reservoir sampling. First tries to load from disk:
      data/openalex/{topic_id}_works_{n}.json
    Only calls the API if the file does not exist.
    """
    # Extract topic ID ("https://openalex.org/T1234" → "T1234")
    topic_id = topic_url.rstrip("/").split("/")[-1]
    # Prepare directory & file paths
    save_dir = os.path.join("../data", "openalex")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{topic_id}_works_{n}.json")

    # Load from disk (if file exists)
    if os.path.exists(save_path):
        print(f"Loading works from disk: {save_path}")
        with open(save_path, "r", encoding="utf-8") as f:
            return json.load(f)

    # API reservoir sampling
    base_url = "https://api.openalex.org/works"
    per_page = 200
    cursor = "*"  # initial cursor for pagination
    reservoir = []
    total_seen = 0

    print(f"Sampling {n} random works for topic {topic_id} via API...")

    while True:
        url = f"{base_url}?filter=primary_topic.id:{topic_id}&per_page={per_page}&cursor={cursor}"
        response = requests.get(url)

        if response.status_code != 200:
            raise Exception(f"OpenAlex API request failed: {response.text}")

        data = response.json()
        results = data.get("results", [])

        if not results:
            break

        for work in results:
            total_seen += 1

            if len(reservoir) < n:
                reservoir.append(work)
            else:
                # Reservoir sampling: randomly replace existing items
                s = random.randint(1, total_seen)
                if s <= n:
                    reservoir[s - 1] = work

        cursor = data.get("meta", {}).get("next_cursor")
        if not cursor:
            break  # end of pagination

    if not reservoir:
        print(f"No works found for topic {topic_id}")
        return []

    print(f"Processed {total_seen} works; sample size: {len(reservoir)}")

    # Save results as JSON
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(reservoir, f, indent=2, ensure_ascii=False)

    print(f"Saved results to: {save_path}")

    return reservoir


def load_topic_title_abstract(topic_url):
    """
    Loads works via get_works_for_topic, rebuilds abstracts safely, and returns
    a list of dictionaries with OpenAlex ID and combined text.

    Filtering by type/language/title/abstract/length is intentionally NOT done here,
    because get_works_for_topic() already enforces the same screening criteria.

    NOTE: If texts appear lowercased later, this is caused by _normalize_text()
    in cluster_topic(), not by this loader.
    """

    def reconstruct_abstract(abstract_inverted_index):
        """Safely rebuild abstract from OpenAlex abstract_inverted_index."""
        if not abstract_inverted_index or not isinstance(abstract_inverted_index, dict):
            return None

        clean_items = []
        for word, positions in abstract_inverted_index.items():
            if not isinstance(word, str):
                continue
            if not isinstance(positions, list):
                continue

            positions = [p for p in positions if isinstance(p, int) and p >= 0]
            if not positions:
                continue

            clean_items.append((word, positions))

        if not clean_items:
            return None

        max_pos = max(pos for _, positions in clean_items for pos in positions)
        words = [""] * (max_pos + 1)

        for word, positions in clean_items:
            for pos in positions:
                if 0 <= pos < len(words):
                    words[pos] = word

        text = " ".join(w for w in words if w)
        return text if text.strip() else None

    raw_works = get_works_for_topic(topic_url=topic_url)

    papers: list[dict[str, str]] = []

    for w in raw_works:
        if not isinstance(w, dict):
            continue

        work_id = w.get("id")
        title = w.get("title")
        inv = w.get("abstract_inverted_index")

        if not work_id or not title or not inv:
            continue

        abstract = reconstruct_abstract(inv)
        if not abstract:
            continue

        combined = f"{title}. {abstract}"

        papers.append({
            "id": str(work_id),
            "title": title,
            "abstract": abstract,
            "text": combined
        })

    return papers

