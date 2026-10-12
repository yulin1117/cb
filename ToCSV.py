from __future__ import annotations
import csv
import re
import json
import pandas as pd 
from pathlib import Path
from typing import Any
def _strip_openalex_id(url_or_id: str) -> str:
    return str(url_or_id).rstrip("/").split("/")[-1]


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _dedupe_keep_order(values: list[str]) -> list[str]:
    seen = set()
    out = []
    for v in values:
        if not v:
            continue
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def _join_pipe(values: list[str]) -> str:
    values = [str(v).strip() for v in values if str(v).strip()]
    values = _dedupe_keep_order(values)
    return "|".join(values)

"""錯的
def _extract_venue(work: dict[str, Any]) -> str:
    primary_location = work.get("primary_location") or {}
    if not isinstance(primary_location, dict):
        return ""

    for value in [
        primary_location.get("raw_source_name"),
        (
            (primary_location.get("source") or {}).get("display_name")
            if isinstance(primary_location.get("source"), dict)
            else None
        ),
    ]:
        if value:
            return str(value)

    return ""
"""
def _extract_venue(work: dict[str, Any]) -> str:
    primary_location = work.get("primary_location") or {}
    if not isinstance(primary_location, dict):
        return ""

    for value in [
        # 1. 優先取標準化後的 source display_name
        (
            (primary_location.get("source") or {}).get("display_name")
            if isinstance(primary_location.get("source"), dict)
            else None
        ),
        # 2. 備用取原始的 raw_source_name
        primary_location.get("raw_source_name"),
    ]:
        if value:
            return str(value)

    return ""

def _extract_venue_type(work: dict[str, Any]) -> str:
    primary_location = work.get("primary_location") or {}
    if not isinstance(primary_location, dict):
        return ""
    source = primary_location.get("source") or {}
    if isinstance(source, dict):
        return str(source.get("type") or "").strip()
    return ""


def _extract_authors(work: dict[str, Any]) -> str:
    authorships = work.get("authorships") or []
    authors = []

    for authorship in authorships:
        if not isinstance(authorship, dict):
            continue
        author = authorship.get("author") or {}
        if not isinstance(author, dict):
            continue
        name = author.get("display_name")
        if name:
            authors.append(str(name))

    return _join_pipe(authors)


def _extract_institutions(work: dict[str, Any]) -> str:
    authorships = work.get("authorships") or []
    institutions = []

    for authorship in authorships:
        if not isinstance(authorship, dict):
            continue
        for inst in authorship.get("institutions") or []:
            if not isinstance(inst, dict):
                continue
            name = inst.get("display_name")
            if name:
                institutions.append(str(name))

    return _join_pipe(institutions)


def _extract_countries(work: dict[str, Any]) -> str:
    authorships = work.get("authorships") or []
    countries = []

    for authorship in authorships:
        if not isinstance(authorship, dict):
            continue

        auth_countries = authorship.get("countries")
        if isinstance(auth_countries, list):
            countries.extend([str(c) for c in auth_countries if c])

        for inst in authorship.get("institutions") or []:
            if not isinstance(inst, dict):
                continue
            country_code = inst.get("country_code")
            if country_code:
                countries.append(str(country_code))

    return _join_pipe(countries)

def _extract_field(work: dict[str, Any]) -> str:
    """
    primary_topic -> field -> display_name
    """
    primary_topic = work.get("primary_topic")
    if isinstance(primary_topic, dict):
        field_obj = primary_topic.get("field")
        if isinstance(field_obj, dict) and field_obj.get("display_name"):
            return str(field_obj.get("display_name")).strip()
    return ""
def _work_to_row(
    work: dict[str, Any],
    topic_name: str,
) -> dict[str, Any]:
    work_id = _strip_openalex_id(work.get("id", ""))

    # 1. DERIVED STRUCTURAL 計算
    authorships = work.get("authorships") or []
    author_count = len(authorships) if isinstance(authorships, list) else 0

    inst_count = work.get("institutions_distinct_count")
    if inst_count is None:
        unique_insts = set()
        for a in authorships:
            if isinstance(a, dict):
                for inst in a.get("institutions") or []:
                    if isinstance(inst, dict) and inst.get("display_name"):
                        unique_insts.add(inst.get("display_name"))
        inst_count = len(unique_insts)

    cntry_count = work.get("countries_distinct_count")
    if cntry_count is None:
        unique_countries = set()
        for a in authorships:
            if isinstance(a, dict):
                for c in a.get("countries") or []:
                    if c:
                        unique_countries.add(str(c))
        cntry_count = len(unique_countries)

    # 2. IMPACT 欄位解析
    citation_percentile = ""
    pct_obj = work.get("citation_normalized_percentile")
    if isinstance(pct_obj, dict):
        pct_val = pct_obj.get("value")
        if pct_val is not None:
            citation_percentile = str(pct_val)

    # 3. DESCRIPTIVE (Open Access Status)
    oa_status = ""
    oa_obj = work.get("open_access")
    if isinstance(oa_obj, dict):
        oa_status = str(oa_obj.get("oa_status") or "")

    return {
        # Context
        "field": _extract_field(work),
        "topic": topic_name,
        # Paper ID
        "id": work_id,
        # CONTENT
        "title": str(work.get("title") or "").strip(),
        "abstract": str(work.get("reconstructed_abstract") or "").strip(),
        # BIBLIOGRAPHIC
        "authors": _extract_authors(work),
        "publication_year": work.get("publication_year", "") or "",
        "venue": _extract_venue(work),
        # DESCRIPTIVE
        "paper_type": str(work.get("type") or "").strip(),
        "venue_type": _extract_venue_type(work),
        "institutions": _extract_institutions(work),
        "countries": _extract_countries(work),
        "open_access_status": oa_status,
        # DERIVED STRUCTURAL
        "author_count": author_count,
        "institution_count": inst_count,
        "country_count": cntry_count,
        # IMPACT
        "citation_count": work.get("cited_by_count", "") if work.get("cited_by_count") is not None else "",
        "citation_percentile": citation_percentile,
    }




def dataset_to_csv(
    dataset_csv: str | Path = "../data/openalex/openalex_dataset_260t.csv",  # 👈 新增：260 個標準 Topics 白名單檔案
    topics_base_dir: str | Path = "../260tout/topics",
    data_dir: str | Path = "../data/openalex",  # 👈 新增：指向原始 works.json 所在的目錄
    output_csv: str | Path = "../260topics_out/openalex/papers_260t_change_venue.csv",
    deduplicate_papers: bool = True,
) -> Path:
    """
    從本地已儲存的 JSON 檔案直接轉換並建置 papers.csv，完全不需要連線 OpenAlex API。
    """
    dataset_csv = Path(dataset_csv)
    topics_base_dir = Path(topics_base_dir)
    data_dir = Path(data_dir)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "field",
        "topic",
        "id",
        "title",
        "abstract",
        "authors",
        "publication_year",
        "venue",
        "paper_type",
        "venue_type",
        "institutions",
        "countries",
        "open_access_status",
        "author_count",
        "institution_count",
        "country_count",
        "citation_count",
        "citation_percentile",
    ]

    if not topics_base_dir.exists():
        print(f"Error: Base directory {topics_base_dir} does not exist.")
        return output_csv

    #topic_dirs = sorted([d for d in topics_base_dir.iterdir() if d.is_dir()])
    # 🎯 讀取 openalex_dataset.csv 中的 260 個 Topic 白名單
    if not dataset_csv.exists():
        print(f"Error: Dataset CSV whitelist file {dataset_csv} does not exist.")
        return output_csv

    df_dataset = pd.read_csv(dataset_csv)
    
    # 取得去重且保持順序的 260 個 Topic 目錄清單
    seen_tids = set()
    topic_dirs = []

    for raw_val in df_dataset['OpenAlex-Topic'].dropna():
        match = re.search(r'(T\d+)', str(raw_val))
        if match:
            clean_tid = match.group(1)
            if clean_tid not in seen_tids:
                seen_tids.add(clean_tid)
                topic_dirs.append(topics_base_dir / clean_tid)
    rows: list[dict[str, Any]] = []
    seen_papers: set[str] = set()

    for topic_dir in topic_dirs:
        topic_id = topic_dir.name
        reps_path = topic_dir / "final_verified_papers.json"
        
        # ─────────────────────────────────────────────────────────────
        # 🎯 修改這裡：直接從 data_dir 讀取 {topic_id}_works.json
        # ─────────────────────────────────────────────────────────────
        works_path = data_dir / f"{topic_id}_works.json"

        # 檢查必備檔案
        if not reps_path.exists():
            continue
        if not works_path.exists():
            print(f"Skipping {topic_id}: missing local works metadata file ({works_path})")
            continue

        try:
            reps = _load_json(reps_path)
            raw_works = _load_json(works_path)
        except Exception as e:
            print(f"Skipping {topic_id}: failed to load JSON files ({e})")
            continue

        # 取得 Topic Name
        topic_name = reps.get("topic_name", "")
        if not topic_name:
            labels_path = topic_dir / "topicgpt_labels.json"
            if labels_path.exists():
                labels = _load_json(labels_path)
                topic_name = (labels.get("cluster_result") or {}).get("topic_name", "")

        if not topic_name:
            print(f"Skipping {topic_id}: missing topic_name in {reps_path}")
            continue

        papers = reps.get("papers", [])
        if not isinstance(papers, list) or not papers:
            print(f"Skipping {topic_id}: 'papers' is empty or not a list in {reps_path}")
            continue

        # 建立該 Topic 內部完整的本地 Work 查找字典: paper_id -> raw_work_dict
        local_works_lookup: dict[str, dict[str, Any]] = {}
        if isinstance(raw_works, list):
            for w in raw_works:
                if isinstance(w, dict) and w.get("id"):
                    pid = _strip_openalex_id(w.get("id"))
                    local_works_lookup[pid] = w

        print(f"Processing topic {topic_id} ({topic_name}) with {len(papers)} verified papers...")

        for paper in papers:
            if not isinstance(paper, dict):
                continue

            paper_id = _strip_openalex_id(paper.get("id", ""))
            if not paper_id:
                continue

            if deduplicate_papers and paper_id in seen_papers:
                continue
            seen_papers.add(paper_id)

            # 直接從本地查找完整的 work 物件
            work = local_works_lookup.get(paper_id)
            if not work:
                work = paper  # fallback

            # 本地解析欄位
            row = _work_to_row(
                work=work,
                topic_name=topic_name,
            )
            rows.append(row)

    # 寫入最終 CSV
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n🎉 Successfully saved {len(rows)} papers from {len(topic_dirs)} topics to: {output_csv}")
    return output_csv


if __name__ == "__main__":
    dataset_to_csv()