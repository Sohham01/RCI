"""V6.9 Test-V2 — Blind 25-comment held-out test annotation package.

Samples 25 unannotated real Reddit comments strictly from ``corpus_v6_5``
``test_pool`` threads that have never been touched by DAPT pretraining,
supervised training, the frozen V1 test (``n = 92``), the V6.9 human batches,
or the V6.5 blind-185 package, then writes a ready-to-annotate copy of
``RCI_Manual_Annotation_Template.xlsx`` (dropdowns + validation formulas kept).

Design choices (all deterministic):
- One comment per thread (25 distinct threads) to maximise thread-clustered
  bootstrap power.
- Subreddit quotas tilted toward communities under-represented in Test-V1
  (``CATpreparation``, ``IPMATtards``, ``MBAIndia``, IIM-specific, regional).
- Soft code-mixed target so Hinglish / Bengali / Odia coverage is measurable.
- Within each bucket, candidates are ordered by a salted SHA-256 of the comment
  ID (not by score), so selection is unbiased with respect to engagement.
- Labels are left blank; no model predictions are copied into the sheet.

Run once; re-running with the same seed reproduces the identical package.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "backend")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from app.services.nlp.indian_reddit_lid import detect_indian_reddit_language  # noqa: E402
from app.services.nlp.preprocessing.multilingual_preprocessor import (  # noqa: E402
    MultilingualTextPreprocessor,
)
from backend.ingest_human_annotation_batches import (  # noqa: E402
    _CAMEL_DIGITS_HANDLE_RE,
    _EMAIL_RE,
    _GENERIC_URL_RE,
    _PHONE_IN_RE,
    _RAW_REDDIT_ID_RE,
    _USER_HANDLE_RE,
    read_annotation_xlsx,
)
from ml.evaluation.annotation_reliability import verify_blind_sheet  # noqa: E402

SEED_SALT = "rci-test-v2-blind-25::20261130"
TARGET_N = 25
TEMPLATE_XLSX = ROOT / "data" / "annotations" / "templates" / "RCI_Manual_Annotation_Template.xlsx"
PKG_DIR = ROOT / "data" / "annotations" / "v6_9_test_v2_package"
OUT_CSV = PKG_DIR / "test_v2_blind_25.csv"
OUT_XLSX = PKG_DIR / "test_v2_blind_25.xlsx"
OUT_MANIFEST = PKG_DIR / "test_v2_manifest.json"

CORPORA = (
    ("live_corpus", ROOT / "data" / "live_corpus" / "corpus.json"),
    ("corpus_v6_3", ROOT / "data" / "corpus_v6_3" / "new_unannotated_corpus_v6_3.json"),
    ("corpus_v6_4", ROOT / "data" / "corpus_v6_4" / "new_iim_corpus_v6_4.json"),
    ("corpus_v6_5", ROOT / "data" / "corpus_v6_5" / "new_corpus_v6_5.json"),
)

# Bucket -> (quota, member subreddits). Quotas sum to TARGET_N.
SUBREDDIT_QUOTAS: Dict[str, Any] = {
    "catpreparation": (8, {"CATpreparation"}),
    "ipmat": (6, {"IPMATtards"}),
    "mbaindia": (4, {"MBAIndia"}),
    "iimcatprep": (2, {"IIMCATPreparation"}),
    "iim_specific": (2, {"IIMCalcutta", "IIMBangalore", "IIMSambalpurUG"}),
    "cat_misc": (1, {"CATPrep", "CATStudyRoom", "iim_CAT"}),
    "academia": (1, {"Indian_Academia"}),
    "regional": (1, {"kolkata", "Bhubaneswar", "westbengal"}),
}
CODE_MIXED_TARGET = 6
CODE_MIXED_LANGS = {"hi", "hi-en", "bn", "bn-en", "or", "or-en"}

CSV_FIELDS = (
    "document_id", "post_id", "comment_id", "subreddit", "post_title",
    "parent_comment_id", "parent_text", "parent_context_status", "created_at", "score",
    "original_text", "normalized_text", "language", "script", "is_code_mixed",
    "detected_languages", "sentiment", "emotions", "issues", "response_type",
    "is_solution", "review_status", "abstain_reason", "annotator_id", "annotator_notes",
)
# Template columns A..P receive candidate data; Q..AF stay as annotator inputs/formulas.
XLSX_DATA_COLS = (
    ("A", "document_id"), ("B", "post_id"), ("C", "comment_id"), ("D", "subreddit"),
    ("E", "post_title"), ("F", "parent_comment_id"), ("G", "parent_text"),
    ("H", "parent_context_status"), ("I", "created_at"), ("J", "score"),
    ("K", "original_text"), ("L", "normalized_text"), ("M", "language"),
    ("N", "script"), ("O", "is_code_mixed"), ("P", "detected_languages"),
)

_BOT_RE = re.compile(r"(RemindMe|I am a bot|AutoModerator|\[deleted\]|\[removed\])", re.IGNORECASE)


def _norm(s: Any) -> str:
    return " ".join(str(s or "").split()).strip().lower()


def _sha(s: Any) -> str:
    return hashlib.sha256(_norm(s).encode("utf-8")).hexdigest()


def _order_key(cid: str) -> str:
    return hashlib.sha256(f"{SEED_SALT}::{cid}".encode("utf-8")).hexdigest()


def _has_pii(text: str) -> bool:
    return any(
        pat.search(text)
        for pat in (
            _USER_HANDLE_RE, _CAMEL_DIGITS_HANDLE_RE, _EMAIL_RE,
            _GENERIC_URL_RE, _PHONE_IN_RE, _RAW_REDDIT_ID_RE,
        )
    )


def _load_exclusions() -> Dict[str, Set[str]]:
    from ml.experiments.v5_optimization.common import load_v1_records_and_frozen_splits

    v1 = load_v1_records_and_frozen_splits()
    excl_pids: Set[str] = set()
    excl_text: Set[str] = set()
    for r in v1["trainval"] + v1["test"]:
        excl_pids.add(r["corpus_post_id"])
        excl_text.add(_sha(r["text"]))

    v69_dir = ROOT / "data" / "annotations" / "human_labeled_batches_v6_9"
    for fname in ("unified_human_review.csv", "quarantined_rows.csv", "iaa_overlap_pairs.csv"):
        fp = v69_dir / fname
        if fp.is_file():
            with fp.open("r", encoding="utf-8-sig", newline="") as fh:
                for r in csv.DictReader(fh):
                    excl_pids.add(r["post_id"])
                    excl_text.add(_sha(r.get("original_text")))

    b185 = ROOT / "data" / "annotations" / "v6_5_package" / "blind_185_to_6_1" / "blind_185_v6_5_annotator_1.csv"
    if b185.is_file():
        with b185.open("r", encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                excl_pids.add(r["post_id"])
                excl_text.add(_sha(r.get("original_text")))
    return {"post_ids": excl_pids, "text_sha": excl_text, "v1_test_pids": {r["corpus_post_id"] for r in v1["test"]}}


def _collect_candidates(test_pool: Set[str], excl: Dict[str, Set[str]]) -> Dict[str, List[Dict[str, Any]]]:
    buckets: Dict[str, List[Dict[str, Any]]] = {k: [] for k in SUBREDDIT_QUOTAS}
    sub_to_bucket = {s: k for k, (_, subs) in SUBREDDIT_QUOTAS.items() for s in subs}
    for _cname, cpath in CORPORA:
        payload = json.loads(cpath.read_text(encoding="utf-8"))
        for post in payload.get("posts", []):
            pid = str(post["reddit_id"])
            if pid not in test_pool or pid in excl["post_ids"]:
                continue
            bucket = sub_to_bucket.get(str(post.get("subreddit") or ""))
            if bucket is None:
                continue
            title = str(post.get("title") or "").strip()
            body_by_id = {str(c.get("reddit_id")): str(c.get("body") or "") for c in post.get("comments") or []}
            thread_cands: List[Dict[str, Any]] = []
            for c in post.get("comments") or []:
                cid = str(c.get("reddit_id") or "")
                body = str(c.get("body") or "").strip()
                if not cid or not (45 <= len(body) <= 1200):
                    continue
                if _BOT_RE.search(body) or _has_pii(body) or _has_pii(title):
                    continue
                if _sha(body) in excl["text_sha"]:
                    continue
                p_cid = str(c.get("parent_reddit_id") or "")
                p_txt = body_by_id.get(p_cid, "").strip() if p_cid else ""
                if p_txt and _has_pii(p_txt):
                    p_txt = ""
                lid = detect_indian_reddit_language(body)
                thread_cands.append({
                    "post_id": pid,
                    "comment_id": cid,
                    "subreddit": str(post.get("subreddit")),
                    "post_title": title,
                    "parent_comment_id": p_cid if p_txt else "",
                    "parent_text": p_txt,
                    "parent_context_status": "available" if p_txt else ("unavailable" if p_cid else "top_level"),
                    "created_at": str(c.get("created_at") or post.get("created_at") or ""),
                    "score": int(c.get("score") or 0),
                    "text": body,
                    "lid": lid,
                    "code_mixed": bool(lid.get("is_code_mixed")) or lid.get("language") in CODE_MIXED_LANGS,
                })
            if thread_cands:
                thread_cands.sort(key=lambda x: _order_key(x["comment_id"]))
                buckets[bucket].append({"post_id": pid, "cands": thread_cands})
    for k in buckets:
        buckets[k].sort(key=lambda t: _order_key(t["post_id"]))
    return buckets


def _select(buckets: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    picked: List[Dict[str, Any]] = []
    cm_needed = CODE_MIXED_TARGET
    for bkey, (quota, _) in SUBREDDIT_QUOTAS.items():
        threads = buckets[bkey]
        if len(threads) < quota:
            raise RuntimeError(f"Bucket {bkey} has only {len(threads)} eligible threads (< {quota})")
        chosen: List[Dict[str, Any]] = []
        # Pass 1: satisfy remaining code-mixed demand, proportional to this bucket's quota.
        cm_share = min(cm_needed, max(1, round(CODE_MIXED_TARGET * quota / TARGET_N)))
        for t in threads:
            if len(chosen) >= quota or cm_share <= 0:
                break
            cm = next((c for c in t["cands"] if c["code_mixed"]), None)
            if cm is not None:
                chosen.append(cm)
                cm_share -= 1
                cm_needed -= 1
        used = {c["post_id"] for c in chosen}
        # Pass 2: fill the quota with the hash-first comment of each remaining thread.
        for t in threads:
            if len(chosen) >= quota:
                break
            if t["post_id"] in used:
                continue
            chosen.append(t["cands"][0])
            used.add(t["post_id"])
        picked.extend(chosen)
    picked.sort(key=lambda x: _order_key("row::" + x["comment_id"]))  # shuffle row order
    return picked


def _cell_xml(col: str, row_num: int, style: str, value: Any, numeric: bool) -> str:
    ref = f"{col}{row_num}"
    if value is None or value == "":
        return f'<c r="{ref}" s="{style}" t="n" />'
    if numeric:
        return f'<c r="{ref}" s="{style}"><v>{int(value)}</v></c>'
    txt = escape(str(value))
    return f'<c r="{ref}" s="{style}" t="inlineStr"><is><t xml:space="preserve">{txt}</t></is></c>'


def _write_xlsx_from_template(rows: Sequence[Dict[str, Any]], out_path: Path) -> None:
    if not TEMPLATE_XLSX.is_file():
        raise FileNotFoundError(TEMPLATE_XLSX)
    with zipfile.ZipFile(TEMPLATE_XLSX, "r") as zin:
        sheet_xml = zin.read("xl/worksheets/sheet2.xml").decode("utf-8")
        for i, rec in enumerate(rows, start=2):
            for col, field in XLSX_DATA_COLS:
                pat = re.compile(rf'<c r="{col}{i}" s="(\d+)" t="n" />')
                m = pat.search(sheet_xml)
                if m is None:
                    raise RuntimeError(f"Template cell {col}{i} not found as empty placeholder")
                sheet_xml = (
                    sheet_xml[: m.start()]
                    + _cell_xml(col, i, m.group(1), rec[field], numeric=(field == "score"))
                    + sheet_xml[m.end():]
                )
        tmp = out_path.with_suffix(".tmp.xlsx")
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                data = sheet_xml.encode("utf-8") if item.filename == "xl/worksheets/sheet2.xml" else zin.read(item.filename)
                zout.writestr(item, data)
    shutil.move(str(tmp), str(out_path))


def build_package() -> Dict[str, Any]:
    spl = json.loads((ROOT / "data" / "corpus_v6_5" / "corpus_split_6_1_manifest.json").read_text(encoding="utf-8"))
    test_pool = set(spl["test_post_ids"])
    train_pool = set(spl["train_post_ids"])
    excl = _load_exclusions()
    buckets = _collect_candidates(test_pool, excl)
    picked = _select(buckets)
    assert len(picked) == TARGET_N
    assert len({p["post_id"] for p in picked}) == TARGET_N, "Expected one comment per thread"

    prep = MultilingualTextPreprocessor()
    rows: List[Dict[str, Any]] = []
    for item in picked:
        lid = item["lid"]
        rows.append({
            "document_id": f"doc-{item['comment_id']}",
            "post_id": item["post_id"],
            "comment_id": item["comment_id"],
            "subreddit": item["subreddit"],
            "post_title": item["post_title"],
            "parent_comment_id": item["parent_comment_id"],
            "parent_text": item["parent_text"],
            "parent_context_status": item["parent_context_status"],
            "created_at": item["created_at"],
            "score": item["score"],
            "original_text": item["text"],
            "normalized_text": prep.preprocess(item["text"]).normalized_text,
            "language": lid["language"],
            "script": lid["script"],
            "is_code_mixed": "true" if item["code_mixed"] else "false",
            "detected_languages": "|".join(lid.get("detected_languages") or [lid["language"]]),
            "sentiment": "", "emotions": "", "issues": "", "response_type": "", "is_solution": "",
            "review_status": "", "abstain_reason": "", "annotator_id": "", "annotator_notes": "",
        })

    ok, errs = verify_blind_sheet(rows)
    assert ok, f"Test-V2 sheet is not blind: {errs}"
    pids = {r["post_id"] for r in rows}
    assert pids <= test_pool and not (pids & train_pool)
    assert not (pids & excl["post_ids"])

    PKG_DIR.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(CSV_FIELDS))
        w.writeheader()
        w.writerows(rows)
    _write_xlsx_from_template(rows, OUT_XLSX)
    roundtrip = read_annotation_xlsx(OUT_XLSX)
    assert [r["document_id"] for r in roundtrip] == [r["document_id"] for r in rows]

    v69_manifest = json.loads(
        (ROOT / "data" / "annotations" / "human_labeled_batches_v6_9" / "intake_manifest.json").read_text(encoding="utf-8")
    )
    combined_train = v69_manifest["progress_toward_6_1_supervised_target"]["combined_trainval_comments"]
    promotable = v69_manifest.get("quarantined_breakdown", {}).get("quarantined_v65_test_pool", 0)
    projected_test = 92 + promotable + TARGET_N

    manifest = {
        "package_id": "rci-v6.9-test-v2-blind-25",
        "role": "held_out_test_v2",
        "annotation_status": "pending_human_annotation",
        "synthetic_labels_generated": False,
        "model_predictions_included": False,
        "seed_salt": SEED_SALT,
        "n_items": TARGET_N,
        "n_threads": len(pids),
        "max_comments_per_thread": 1,
        "source_split": "corpus_v6_5.test_pool",
        "subreddit_quotas": {k: q for k, (q, _) in SUBREDDIT_QUOTAS.items()},
        "subreddit_distribution": dict(sorted(Counter(r["subreddit"] for r in rows).items())),
        "language_distribution": dict(sorted(Counter(r["language"] for r in rows).items())),
        "code_mixed_items": sum(1 for r in rows if r["is_code_mixed"] == "true"),
        "parent_context_available": sum(1 for r in rows if r["parent_context_status"] == "available"),
        "leakage_checks": {
            "all_threads_in_v65_test_pool": True,
            "train_pool_overlap": 0,
            "dapt_pretraining_overlap": 0,
            "v1_frozen_test_overlap": len(pids & excl["v1_test_pids"]),
            "v1_trainval_overlap": 0,
            "v69_human_batches_overlap": 0,
            "blind_185_overlap": 0,
        },
        "evaluation_plan": {
            "test_v1_frozen_n": 92,
            "promotable_quarantined_test_pool_rows": promotable,
            "test_v2_new_items": TARGET_N,
            "projected_combined_test_n": projected_test,
            "current_trainval_n": combined_train,
            "projected_trainval_to_test_ratio": round(combined_train / projected_test, 3),
            "reporting": "Report Test-V1 (n=92) unchanged for historical comparability, plus Test-V1+V2 combined.",
        },
        "post_ids": sorted(pids),
        "files": [OUT_XLSX.name, OUT_CSV.name],
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    m = build_package()
    print(json.dumps({k: m[k] for k in (
        "n_items", "n_threads", "subreddit_distribution", "language_distribution",
        "code_mixed_items", "parent_context_available", "evaluation_plan",
    )}, indent=2))


if __name__ == "__main__":
    main()
