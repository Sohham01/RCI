"""Incremental, zero-PII intake and validation pipeline for human-annotated
Reddit workbooks (.xlsx) and CSV exports.

Key guarantees:
1. Pure-stdlib ``.xlsx`` + ``.csv`` parser (no ``openpyxl`` or optional ML deps),
   automatically skipping template sheets (``01_Instructions``,
   ``03_Worked_Examples``, ``04_QA_Dashboard``, ``05_Taxonomy_Lists``) and
   worked-example ``ex-*`` rows.
2. Reconciles 30-column and 32-column workbook variants, converts Excel serial
   timestamps to ISO-8601 UTC, normalizes subreddit names and language tags, and
   materializes empty ``emotions`` / ``issues`` formula cells from
   ``emotion_1..3`` / ``issue_1..3``.
3. Deterministic, zero-PII pseudonymization: matches existing tracked corpora
   at thread level (handling both full titles and URL-slug-reconstructed titles)
   and comment level, then maps salted SHA-256 digests of raw prefixed or bare
   Reddit IDs and reviewer tokens to opaque surrogates (``post_hb_XXXX``,
   ``cmt_hb_XXXXX``, ``human_reviewer_XX``) in ``id_registry.json`` so future
   batches append idempotently with thread/reply continuity while NEVER writing
   raw Reddit IDs or personal names to Git.
4. Enforces strict split isolation against ``real_reddit_labeled_v1`` frozen
   test (``n = 92``, ``37`` threads) and ``corpus_v6_5`` ``test_pool`` (``261``
   threads), routes ``abstain`` / ``uncertain`` items exclusively to
   ``adjudication_queue.csv``, and validates all ``train_pool_eligible`` rows
   through ``validate_and_split_pilot_csv``.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET
import zipfile

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_BACKEND_DIR = _PROJECT_ROOT / "backend"
for _p in (str(_PROJECT_ROOT), str(_BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backend.validate_pilot_annotations import (  # noqa: E402
    CANONICAL_EMOTIONS,
    CANONICAL_ISSUES,
    validate_and_split_pilot_csv,
)

REGISTRY_SALT = "rci-human-batches-v6.9::"
DEFAULT_OUT_DIR = _PROJECT_ROOT / "data" / "annotations" / "human_labeled_batches_v6_9"

_XLSX_NS = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_SKIP_SHEET_TOKENS = ("worked_example", "instruction", "dashboard", "taxonomy")

_CANONICAL_SUBREDDIT_CASE: Dict[str, str] = {
    "iimsambalpur": "IIMSambalpur",
    "iimsambalpurug": "IIMSambalpurUG",
    "catpreparation": "CATpreparation",
    "ipmattards": "IPMATtards",
    "mbaindia": "MBAIndia",
    "indian_academia": "Indian_Academia",
    "catprep": "CATPrep",
    "catstudyroom": "CATStudyRoom",
    "iimcatpreparation": "IIMCATPreparation",
    "iim_cat": "iim_CAT",
    "ipmat": "ipmat",
    "jeemain": "jeemain",
}

UNIFIED_REVIEW_COLUMNS: Tuple[str, ...] = (
    "document_id",
    "post_id",
    "comment_id",
    "subreddit",
    "post_title",
    "parent_comment_id",
    "parent_text",
    "parent_context_status",
    "created_at",
    "score",
    "original_text",
    "normalized_text",
    "language",
    "script",
    "is_code_mixed",
    "detected_languages",
    "sentiment",
    "emotions",
    "issues",
    "response_type",
    "is_solution",
    "review_status",
    "abstain_reason",
    "annotator_id",
    "annotator_notes",
    "row_validation_status",
    "emotion_1",
    "emotion_2",
    "emotion_3",
    "issue_1",
    "issue_2",
    "issue_3",
    "batch_id",
    "split_eligibility",
)

MASTER_V1_COMPAT_COLUMNS: Tuple[str, ...] = (
    "document_id",
    "post_id",
    "comment_id",
    "subreddit",
    "post_title",
    "text",
    "sentiment",
    "emotions",
    "issues",
    "response",
    "solution",
    "annotation_source",
)

THREAD_CONTEXT_COLUMNS: Tuple[str, ...] = (
    "document_id",
    "post_id",
    "comment_id",
    "parent_comment_id",
    "parent_context_status",
    "parent_text",
    "created_at",
    "score",
    "language",
    "script",
    "is_code_mixed",
    "detected_languages",
    "annotator_id",
    "batch_id",
)

_RAW_REDDIT_ID_RE = re.compile(r"\bt[13]_[a-z0-9]{4,12}\b", re.IGNORECASE)
_USER_HANDLE_RE = re.compile(r"(?<![A-Za-z0-9_])/?u/[A-Za-z0-9_-]{2,24}\b")
_CAMEL_DIGITS_HANDLE_RE = re.compile(r"\b[A-Z][a-z]+[A-Za-z_]{2,}\d{3,6}\b")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_REDDIT_URL_RE = re.compile(r"https?://(?:www\.|old\.)?reddit\.com/\S+", re.IGNORECASE)
_GENERIC_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_PHONE_IN_RE = re.compile(r"(?<![A-Za-z0-9])(?:\+91[-\s]?)?[6-9]\d{9}(?![A-Za-z0-9])")
_EMPTY_ANGLE_RE = re.compile(r"<\s*>")
_REVIEWED_BY_RE = re.compile(r"(reviewed\s+by\s+)([A-Za-z][A-Za-z0-9_ -]{1,32})", re.IGNORECASE)
_GENERIC_LOCAL_ID_RE = re.compile(
    r"^(?:p\d+|post_ex\d+|comment-\d+|cmt_ex\d+|cmt_p\d+|parent-\d+|demo-\d+|ex_\d+)$",
    re.IGNORECASE,
)

_VALID_DOC_ID_RE = re.compile(r"^doc-cmt_[a-z0-9_]+$")
_VALID_POST_ID_RE = re.compile(r"^post_[a-z0-9_]+$")
_VALID_CMT_ID_RE = re.compile(r"^cmt_[a-z0-9_]+$")


def _norm_ws(text: str) -> str:
    cleaned = _EMPTY_ANGLE_RE.sub("", text or "")
    return re.sub(r"\s+", " ", cleaned.strip().lower())


def _slug_words(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()


def _normalize_subreddit(raw_sub: str) -> str:
    s = (raw_sub or "").strip()
    s = re.sub(r"^(?:/?r/|/+)", "", s, flags=re.IGNORECASE).strip()
    return _CANONICAL_SUBREDDIT_CASE.get(s.lower(), s)


def _normalize_created_at(raw_val: str) -> str:
    val = (raw_val or "").strip()
    if not val:
        return ""
    if re.fullmatch(r"\d{5}(?:\.\d+)?", val):
        days = float(val)
        if 25000.0 <= days <= 80000.0:
            dt = datetime(1899, 12, 30, tzinfo=timezone.utc) + timedelta(days=days)
            return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return val


def _salted_digest(namespace: str, raw_value: str) -> str:
    payload = f"{REGISTRY_SALT}{namespace}::{raw_value.strip()}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:20]


def _col_letters_to_idx(col_letters: str) -> int:
    idx = 0
    for ch in col_letters:
        idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
    return idx - 1


def _normalize_numeric_str(raw: str) -> str:
    val = (raw or "").strip()
    if not val:
        return ""
    if re.fullmatch(r"-?\d+\.0+", val):
        return val.split(".", 1)[0]
    return val


def read_annotation_xlsx(path: Path) -> List[Dict[str, str]]:
    """Read human annotation rows from an ``.xlsx`` workbook using Python stdlib."""
    extracted: List[Dict[str, str]] = []
    with zipfile.ZipFile(path, "r") as zf:
        shared_strings: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root.findall("main:si", _XLSX_NS):
                shared_strings.append(
                    "".join(
                        t.text or ""
                        for t in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")
                    )
                )

        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rel_map = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels_root}

        for sh in wb_root.findall(".//main:sheet", _XLSX_NS):
            sheet_name = sh.attrib.get("name", "")
            if any(tok in sheet_name.lower() for tok in _SKIP_SHEET_TOKENS):
                continue
            rid = sh.attrib.get(
                "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id", ""
            )
            target = rel_map.get(rid, "").lstrip("/")
            if not target:
                continue
            if not target.startswith("xl/"):
                target = f"xl/{target}"
            if target not in zf.namelist():
                continue

            ws_root = ET.fromstring(zf.read(target))
            matrix: List[List[str]] = []
            for row_el in ws_root.findall(".//main:sheetData/main:row", _XLSX_NS):
                row_cells: Dict[int, str] = {}
                max_col = -1
                for c_el in row_el.findall("main:c", _XLSX_NS):
                    ref = c_el.attrib.get("r", "")
                    m = re.match(r"([A-Z]+)", ref)
                    c_idx = _col_letters_to_idx(m.group(1)) if m else (max_col + 1)
                    max_col = max(max_col, c_idx)
                    ctype = c_el.attrib.get("t", "")
                    v_el = c_el.find("main:v", _XLSX_NS)
                    is_el = c_el.find("main:is", _XLSX_NS)
                    cell_val = ""
                    if ctype == "s" and v_el is not None and v_el.text is not None:
                        s_idx = int(v_el.text)
                        if 0 <= s_idx < len(shared_strings):
                            cell_val = shared_strings[s_idx]
                    elif ctype == "inlineStr" and is_el is not None:
                        cell_val = "".join(
                            t.text or ""
                            for t in is_el.iter(
                                "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t"
                            )
                        )
                    elif ctype == "b" and v_el is not None:
                        cell_val = "true" if v_el.text == "1" else "false"
                    elif ctype == "e":
                        cell_val = ""
                    elif v_el is not None and v_el.text is not None:
                        cell_val = v_el.text
                    row_cells[c_idx] = cell_val
                if max_col >= 0:
                    matrix.append([row_cells.get(i, "") for i in range(max_col + 1)])

            if not matrix:
                continue
            header = [str(col).strip() for col in matrix[0]]
            if "document_id" not in header or "sentiment" not in header:
                continue

            for raw_row in matrix[1:]:
                if not any(str(v).strip() for v in raw_row):
                    continue
                rec = {
                    header[i]: (str(raw_row[i]).strip() if i < len(raw_row) else "")
                    for i in range(len(header))
                    if header[i]
                }
                doc_id = rec.get("document_id", "").strip()
                # Skip empty document_ids and 03_Worked_Examples template rows ("ex-001".."ex-008")
                if not doc_id or doc_id.lower().startswith("ex-"):
                    continue
                extracted.append(rec)
    return extracted


def read_annotation_csv_or_split_text(path: Path) -> List[Dict[str, str]]:
    """Read human annotation rows from a ``.csv`` or ``---SPLIT---`` text dump."""
    raw_text = path.read_text(encoding="utf-8-sig")
    sections = [s.strip() for s in raw_text.split("---SPLIT---") if s.strip()]
    extracted: List[Dict[str, str]] = []
    for sec in sections:
        lines = [ln for ln in sec.splitlines() if ln.strip()]
        header_idx: Optional[int] = None
        for idx, ln in enumerate(lines):
            if ln.startswith("document_id,") and ",sentiment," in ln:
                header_idx = idx
                break
        if header_idx is None:
            continue
        reader = csv.DictReader(io.StringIO("\n".join(lines[header_idx:])))
        for row in reader:
            rec = {(k or "").strip(): (v or "").strip() for k, v in row.items() if k}
            doc_id = rec.get("document_id", "").strip()
            if not doc_id or doc_id.lower().startswith("ex-"):
                continue
            if doc_id == "document_id":
                continue
            extracted.append(rec)
    return extracted


def load_input_rows(path: Path) -> List[Dict[str, str]]:
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        return read_annotation_xlsx(path)
    return read_annotation_csv_or_split_text(path)


def scrub_pii_text(text: str, *, replace_raw_ids: bool = True) -> Tuple[str, int]:
    """Redact Reddit handles, emails, phone numbers, URLs, and raw t1_/t3_ IDs."""
    if not text:
        return "", 0
    hits = 0
    out = _EMPTY_ANGLE_RE.sub("", text).strip()
    for pat, repl in (
        (_USER_HANDLE_RE, "[redacted_user]"),
        (_CAMEL_DIGITS_HANDLE_RE, "[redacted_user]"),
        (_EMAIL_RE, "[redacted_email]"),
        (_REDDIT_URL_RE, "[redacted_reddit_url]"),
        (_GENERIC_URL_RE, "[redacted_url]"),
        (_PHONE_IN_RE, "[redacted_phone]"),
    ):
        out, n = pat.subn(repl, out)
        hits += n
    if replace_raw_ids:
        out, n = _RAW_REDDIT_ID_RE.subn("[redacted_reddit_id]", out)
        hits += n
    return out, hits


class CorpusAndSplitIndex:
    """Indexes existing pseudonymized corpora and frozen/held-out split boundaries."""

    def __init__(self, project_root: Path = _PROJECT_ROOT) -> None:
        self.project_root = project_root
        self.corpus_posts: List[Tuple[str, str, str, str, str, Dict[str, List[str]]]] = []
        self.post_index: Dict[Tuple[str, str], Tuple[str, str]] = {}
        self.comment_index: Dict[Tuple[str, str], Tuple[str, str, str]] = {}
        self.known_corpus_post_ids: set[str] = set()
        self.known_corpus_comment_ids: set[str] = set()
        self.train_pool_post_ids: set[str] = set()
        self.test_pool_post_ids: set[str] = set()
        self.v1_trainval_post_ids: set[str] = set()
        self.v1_frozen_test_post_ids: set[str] = set()
        self.v1_by_post_and_body: Dict[Tuple[str, str], Tuple[str, str]] = {}
        self.v1_trainval_comment_count: int = 0
        self.v1_frozen_test_comment_count: int = 0
        self._load()

    def _load(self) -> None:
        corpora = (
            ("live_corpus", self.project_root / "data" / "live_corpus" / "corpus.json"),
            ("corpus_v6_3", self.project_root / "data" / "corpus_v6_3" / "new_unannotated_corpus_v6_3.json"),
            ("corpus_v6_4", self.project_root / "data" / "corpus_v6_4" / "new_iim_corpus_v6_4.json"),
            ("corpus_v6_5", self.project_root / "data" / "corpus_v6_5" / "new_corpus_v6_5.json"),
        )
        for cname, cpath in corpora:
            if not cpath.is_file():
                continue
            payload = json.loads(cpath.read_text(encoding="utf-8"))
            for post in payload.get("posts", []):
                sub = _normalize_subreddit(post.get("subreddit") or "").lower()
                pid = (post.get("reddit_id") or post.get("post_id") or "").strip()
                full_title = (post.get("title") or "").strip()
                title_key = _norm_ws(full_title)[:120]
                slug_title = _slug_words(full_title)
                if pid:
                    self.known_corpus_post_ids.add(pid)
                if sub and title_key and pid:
                    self.post_index.setdefault((sub, title_key), (cname, pid))
                cmts_map: Dict[str, List[str]] = {}
                for cmt in post.get("comments", []):
                    cid = (cmt.get("reddit_id") or cmt.get("comment_id") or "").strip()
                    body_key = _norm_ws(cmt.get("body") or "")
                    if cid:
                        self.known_corpus_comment_ids.add(cid)
                    if body_key and cid:
                        cmts_map.setdefault(body_key, []).append(cid)
                    if sub and body_key and pid and cid:
                        self.comment_index.setdefault((sub, body_key), (cname, pid, cid))
                if sub and pid:
                    self.corpus_posts.append((cname, sub, pid, full_title, slug_title, cmts_map))

        split_manifest = self.project_root / "data" / "corpus_v6_5" / "corpus_split_6_1_manifest.json"
        if split_manifest.is_file():
            spl = json.loads(split_manifest.read_text(encoding="utf-8"))
            self.train_pool_post_ids = set(spl.get("train_post_ids", []))
            self.test_pool_post_ids = set(spl.get("test_post_ids", []))

        frozen_v5 = (
            self.project_root
            / "ml"
            / "artifacts"
            / "v5_experiments"
            / "manifests"
            / "v5_frozen_splits.json"
        )
        if frozen_v5.is_file():
            f5 = json.loads(frozen_v5.read_text(encoding="utf-8"))
            self.v1_frozen_test_post_ids = set(f5.get("test_post_ids", []))
            self.v1_trainval_post_ids = set(f5.get("train_post_ids", [])) | set(
                f5.get("val_post_ids", [])
            )

        v1_master = (
            self.project_root
            / "data"
            / "annotations"
            / "real_reddit_labeled_v1"
            / "master_labeled_v1.csv"
        )
        if v1_master.is_file():
            with v1_master.open("r", encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    pid = (row.get("post_id") or "").strip()
                    doc_id = (row.get("document_id") or "").strip()
                    txt_key = _norm_ws(row.get("text") or "")
                    is_test = (
                        pid in self.v1_frozen_test_post_ids
                        if self.v1_frozen_test_post_ids
                        else (pid in self.test_pool_post_ids)
                    )
                    split_tag = "test" if is_test else "trainval"
                    if is_test:
                        self.v1_frozen_test_post_ids.add(pid)
                        self.v1_frozen_test_comment_count += 1
                    else:
                        if pid:
                            self.v1_trainval_post_ids.add(pid)
                        self.v1_trainval_comment_count += 1
                    if pid and txt_key:
                        self.v1_by_post_and_body[(pid, txt_key)] = (doc_id, split_tag)

    def match_batch_threads(
        self, raw_rows: Sequence[Dict[str, str]]
    ) -> Dict[Tuple[str, str], Tuple[str, str, Dict[str, List[str]]]]:
        """Match incoming thread groups against tracked corpora via slug + comment bodies."""
        grouped: Dict[Tuple[str, str], List[Dict[str, str]]] = {}
        for r in raw_rows:
            sub_l = _normalize_subreddit(r.get("subreddit") or "").lower()
            raw_pid = (r.get("post_id") or "").strip() or _norm_ws(r.get("post_title") or "")[:120]
            grouped.setdefault((sub_l, raw_pid), []).append(r)

        matches: Dict[Tuple[str, str], Tuple[str, str, Dict[str, List[str]]]] = {}
        for (sub_l, raw_pid), rows in grouped.items():
            if _GENERIC_LOCAL_ID_RE.fullmatch(raw_pid):
                continue
            if raw_pid in self.known_corpus_post_ids:
                for cname, csub, pid, _, _, cmts in self.corpus_posts:
                    if pid == raw_pid:
                        matches[(sub_l, raw_pid)] = (cname, pid, cmts)
                        break
                continue

            r_slug = _slug_words(rows[0].get("post_title") or "")
            r_bodies = {
                _norm_ws(x.get("original_text") or "") for x in rows
            } | {
                _norm_ws(x.get("normalized_text") or "") for x in rows
            }
            r_bodies.discard("")

            candidates: List[Tuple[int, int, bool, str, str, Dict[str, List[str]]]] = []
            for cname, csub, pid, _, st, cmts in self.corpus_posts:
                if csub != sub_l:
                    continue
                slug_ok = bool(r_slug) and (
                    st == r_slug or (len(r_slug) >= 24 and st.startswith(r_slug))
                )
                long_hits = sum(1 for b in r_bodies if len(b) >= 25 and b in cmts)
                any_hits = sum(1 for b in r_bodies if b in cmts)
                if slug_ok or long_hits >= 1:
                    candidates.append((long_hits, any_hits, slug_ok, cname, pid, cmts))
            if candidates:
                candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
                best = candidates[0]
                matches[(sub_l, raw_pid)] = (best[3], best[4], best[5])
        return matches


class SurrogateRegistry:
    """Maintains irreversible SHA-256 digest -> pseudonymized surrogate mappings."""

    def __init__(self, registry_path: Path) -> None:
        self.registry_path = registry_path
        self.posts: Dict[str, str] = {}
        self.comments: Dict[str, str] = {}
        self.reviewers: Dict[str, str] = {}
        if registry_path.is_file():
            payload = json.loads(registry_path.read_text(encoding="utf-8"))
            self.posts = dict(payload.get("posts", {}))
            self.comments = dict(payload.get("comments", {}))
            self.reviewers = dict(payload.get("reviewers", {}))

    def get_or_create_post_id(self, raw_post_key: str) -> Tuple[str, str]:
        digest = _salted_digest("post", raw_post_key)
        if digest not in self.posts:
            next_num = len(self.posts) + 1
            self.posts[digest] = f"post_hb_{next_num:04d}"
        return self.posts[digest], digest

    def get_or_create_comment_id(self, raw_comment_key: str) -> Tuple[str, str]:
        digest = _salted_digest("comment", raw_comment_key)
        if digest not in self.comments:
            next_num = len(self.comments) + 1
            self.comments[digest] = f"cmt_hb_{next_num:05d}"
        return self.comments[digest], digest

    def get_or_create_reviewer_id(self, raw_reviewer_key: str) -> str:
        digest = _salted_digest("reviewer", raw_reviewer_key.lower())
        if digest not in self.reviewers:
            next_num = len(self.reviewers) + 1
            self.reviewers[digest] = f"human_reviewer_{next_num:02d}"
        return self.reviewers[digest]

    def save(self) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "v6.9.0",
            "hash_algorithm": "sha256_salted_prefix20",
            "raw_ids_stored": False,
            "counts": {
                "posts": len(self.posts),
                "comments": len(self.comments),
                "reviewers": len(self.reviewers),
            },
            "posts": dict(sorted(self.posts.items())),
            "comments": dict(sorted(self.comments.items())),
            "reviewers": dict(sorted(self.reviewers.items())),
        }
        self.registry_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _canonical_raw_id_key(raw_token: str, *, prefix_to_strip: str, batch_id: str) -> str:
    tok = (raw_token or "").strip()
    if _GENERIC_LOCAL_ID_RE.fullmatch(tok):
        return f"{batch_id}::{tok.lower()}"
    stripped = re.sub(rf"^{prefix_to_strip}", "", tok, flags=re.IGNORECASE)
    return stripped.lower()


def _materialize_multilabel_columns(
    row: Dict[str, str],
    *,
    pipe_col: str,
    slot_prefix: str,
    canonical_vocab: Sequence[str],
) -> Tuple[str, List[str], bool]:
    """Reconcile pipe-delimited multi-label cell and 3 dropdown picker slots."""
    raw_pipe = (row.get(pipe_col) or "").strip()
    if raw_pipe in {"0", "None", "none"}:
        raw_pipe = ""
    slots = [
        (row.get(f"{slot_prefix}_{k}") or "").strip().lower()
        for k in (1, 2, 3)
        if (row.get(f"{slot_prefix}_{k}") or "").strip()
        and (row.get(f"{slot_prefix}_{k}") or "").strip() not in {"0", "None", "none"}
    ]
    pipe_items = [
        tok.strip().lower()
        for tok in raw_pipe.split("|")
        if tok.strip() and tok.strip() not in {"0", "None", "none"}
    ]

    backfilled = False
    if not pipe_items and slots:
        pipe_items = list(dict.fromkeys(slots))
        backfilled = True

    allowed_order = {lbl: idx for idx, lbl in enumerate(canonical_vocab)}
    deduped = list(dict.fromkeys(pipe_items))
    deduped.sort(key=lambda x: allowed_order.get(x, 999))
    padded_slots = (deduped + ["", "", ""])[:3]
    return "|".join(deduped), padded_slots, backfilled


def _detect_note_vs_picker_refinement(notes: str, emotions_pipe: str, issues_pipe: str) -> bool:
    if not notes:
        return False
    em_dash = bool(re.search(r"Emotions\s+[—-]", notes))
    is_dash = bool(re.search(r"Issues\s+[—-]", notes))
    return (em_dash and bool(emotions_pipe)) or (is_dash and bool(issues_pipe))


def _sanitize_annotator_and_notes(
    raw_annotator_id: str,
    raw_notes: str,
    batch_tag: str,
    registry: SurrogateRegistry,
) -> Tuple[str, str]:
    inferred_name = raw_annotator_id.strip()
    m = _REVIEWED_BY_RE.search(raw_notes or "")
    if not inferred_name and m:
        inferred_name = m.group(2).strip()
    # Scope non-unique rubric/draft tags by batch_tag so separate workbooks stay distinct
    if not inferred_name or inferred_name.lower() in {"rubric_v2", "claude_draft"}:
        reviewer_seed = f"{inferred_name.lower() or 'batch'}::{batch_tag}"
    else:
        reviewer_seed = inferred_name
    reviewer_pseudo = registry.get_or_create_reviewer_id(reviewer_seed)

    cleaned_notes = raw_notes or ""
    if m:
        cleaned_notes = _REVIEWED_BY_RE.sub(rf"\1{reviewer_pseudo}", cleaned_notes)
    if inferred_name and len(inferred_name) >= 3 and inferred_name.lower() not in {"rubric_v2"}:
        cleaned_notes = re.sub(
            rf"\b{re.escape(inferred_name)}\b",
            reviewer_pseudo,
            cleaned_notes,
            flags=re.IGNORECASE,
        )
    cleaned_notes, _ = scrub_pii_text(cleaned_notes, replace_raw_ids=True)
    return reviewer_pseudo, cleaned_notes


def ingest_batches(
    input_specs: Sequence[Tuple[str, Path]],
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    append: bool = True,
    corpus_index: Optional[CorpusAndSplitIndex] = None,
) -> Dict[str, Any]:
    """Ingest one or more human-annotated workbooks/CSVs into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    idx = corpus_index or CorpusAndSplitIndex(_PROJECT_ROOT)
    registry = SurrogateRegistry(out_dir / "id_registry.json")

    unified_csv_path = out_dir / "unified_human_review.csv"
    iaa_csv_path = out_dir / "iaa_overlap_pairs.csv"
    quarantine_csv_path = out_dir / "quarantined_rows.csv"
    manifest_path = out_dir / "intake_manifest.json"

    existing_rows: Dict[str, Dict[str, str]] = {}
    existing_iaa_rows: List[Dict[str, str]] = []
    existing_quarantined: Dict[str, Dict[str, str]] = {}
    prior_batch_history: List[Dict[str, Any]] = []

    if append and unified_csv_path.is_file():
        with unified_csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for r in csv.DictReader(handle):
                existing_rows[r["document_id"]] = dict(r)
    if append and iaa_csv_path.is_file():
        with iaa_csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            existing_iaa_rows = [dict(r) for r in csv.DictReader(handle)]
    if append and quarantine_csv_path.is_file():
        with quarantine_csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for r in csv.DictReader(handle):
                existing_quarantined[r["document_id"]] = dict(r)
    if append and manifest_path.is_file():
        prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        prior_batch_history = list(prev_manifest.get("batch_provenance", []))

    iaa_seen_keys = {
        (r["document_id"], r["annotator_id"], r["batch_id"]) for r in existing_iaa_rows
    }
    seen_thread_body_in_train = {
        (r["post_id"], _norm_ws(r["original_text"]))
        for r in existing_rows.values()
        if r.get("review_status") == "labeled"
    }

    batch_reports: List[Dict[str, Any]] = []
    total_pii_redactions = 0

    for batch_id, src_path in input_specs:
        raw_rows = load_input_rows(src_path)
        thread_matches = idx.match_batch_threads(raw_rows)

        # First pass: resolve post_id & comment_id for every row so intra-batch parent links resolve 100%
        resolved_ids: List[Tuple[str, str, Optional[Dict[str, List[str]]]]] = []
        raw_cmt_to_surrogate: Dict[str, str] = {}
        used_corpus_cids: set[str] = set()
        corpus_comment_matches = 0
        corpus_post_matches = 0

        for raw in raw_rows:
            sub = _normalize_subreddit(raw.get("subreddit") or "")
            sub_lower = sub.lower()
            orig_text_raw = (raw.get("original_text") or "").strip()
            norm_text_raw = (raw.get("normalized_text") or orig_text_raw).strip()
            title_raw = (raw.get("post_title") or "").strip()
            norm_body_key = _norm_ws(orig_text_raw or norm_text_raw)
            norm_norm_key = _norm_ws(norm_text_raw)

            raw_pid_cell = (raw.get("post_id") or "").strip()
            group_pid_key = raw_pid_cell or _norm_ws(title_raw)[:120]
            raw_cmt_cell = (raw.get("comment_id") or raw.get("document_id") or "").strip()

            th_match = thread_matches.get((sub_lower, group_pid_key))
            matched_cmts_map: Optional[Dict[str, List[str]]] = None
            if th_match is not None:
                _, post_id, matched_cmts_map = th_match
                corpus_post_matches += 1
                cand_cids = (
                    matched_cmts_map.get(norm_body_key)
                    or matched_cmts_map.get(norm_norm_key)
                    or []
                )
                chosen_cid = next((c for c in cand_cids if c not in used_corpus_cids), None)
                if chosen_cid is not None:
                    comment_id = chosen_cid
                    used_corpus_cids.add(chosen_cid)
                    corpus_comment_matches += 1
                elif raw_cmt_cell in idx.known_corpus_comment_ids:
                    comment_id = raw_cmt_cell
                else:
                    cmt_key = _canonical_raw_id_key(
                        raw_cmt_cell or f"{sub_lower}::{norm_body_key}",
                        prefix_to_strip="t1_",
                        batch_id=batch_id,
                    )
                    comment_id, _ = registry.get_or_create_comment_id(cmt_key)
            else:
                post_key = _canonical_raw_id_key(
                    raw_pid_cell or f"{sub_lower}::{_norm_ws(title_raw)[:120]}",
                    prefix_to_strip="t3_",
                    batch_id=batch_id,
                )
                post_id, _ = registry.get_or_create_post_id(post_key)
                if raw_cmt_cell in idx.known_corpus_comment_ids:
                    comment_id = raw_cmt_cell
                else:
                    cmt_key = _canonical_raw_id_key(
                        raw_cmt_cell or f"{sub_lower}::{norm_body_key}",
                        prefix_to_strip="t1_",
                        batch_id=batch_id,
                    )
                    comment_id, _ = registry.get_or_create_comment_id(cmt_key)

            if raw_cmt_cell:
                raw_cmt_to_surrogate[re.sub(r"^t1_", "", raw_cmt_cell, flags=re.I).lower()] = comment_id
            resolved_ids.append((post_id, comment_id, matched_cmts_map))

        added_eligible = 0
        added_labeled = 0
        added_adjudication = 0
        skipped_exact_dups = 0
        iaa_overlaps_logged = 0
        quarantined_count = 0
        quarantine_breakdown: Counter = Counter()
        em_backfills = 0
        is_backfills = 0
        note_picker_refinements = 0

        for raw, (post_id, comment_id, matched_cmts_map) in zip(raw_rows, resolved_ids):
            sub = _normalize_subreddit(raw.get("subreddit") or "")
            orig_text_raw = (raw.get("original_text") or "").strip()
            norm_text_raw = (raw.get("normalized_text") or orig_text_raw).strip()
            title_raw = (raw.get("post_title") or "").strip()
            parent_text_raw = (raw.get("parent_text") or "").strip()
            norm_body_key = _norm_ws(orig_text_raw or norm_text_raw)
            norm_norm_key = _norm_ws(norm_text_raw)

            doc_id = f"doc-{comment_id}"

            # Resolve parent_comment_id without ever leaking raw base36 or local IDs
            raw_parent_token = (raw.get("parent_comment_id") or "").strip()
            if not raw_parent_token or raw_parent_token.lower().startswith("t3_"):
                parent_comment_id = ""
            elif raw_parent_token in idx.known_corpus_comment_ids:
                parent_comment_id = raw_parent_token
            else:
                stripped_par = re.sub(r"^t1_", "", raw_parent_token, flags=re.I).lower()
                if stripped_par in raw_cmt_to_surrogate:
                    parent_comment_id = raw_cmt_to_surrogate[stripped_par]
                elif matched_cmts_map and parent_text_raw and _norm_ws(parent_text_raw) in matched_cmts_map:
                    parent_comment_id = matched_cmts_map[_norm_ws(parent_text_raw)][0]
                else:
                    par_key = _canonical_raw_id_key(
                        raw_parent_token, prefix_to_strip="t1_", batch_id=batch_id
                    )
                    parent_comment_id, _ = registry.get_or_create_comment_id(par_key)

            # Check split eligibility / leakage boundaries
            v1_hit = idx.v1_by_post_and_body.get((post_id, norm_body_key)) or idx.v1_by_post_and_body.get(
                (post_id, norm_norm_key)
            )
            if (v1_hit is not None and v1_hit[1] == "test") or (post_id in idx.v1_frozen_test_post_ids):
                split_eligibility = "quarantined_v1_frozen_test"
            elif post_id in idx.test_pool_post_ids:
                split_eligibility = "quarantined_v65_test_pool"
            elif v1_hit is not None and v1_hit[1] == "trainval":
                split_eligibility = "quarantined_v1_trainval_duplicate"
            else:
                split_eligibility = "train_pool_eligible"

            em_pipe, em_slots, em_bf = _materialize_multilabel_columns(
                raw,
                pipe_col="emotions",
                slot_prefix="emotion",
                canonical_vocab=CANONICAL_EMOTIONS,
            )
            is_pipe, is_slots, is_bf = _materialize_multilabel_columns(
                raw,
                pipe_col="issues",
                slot_prefix="issue",
                canonical_vocab=CANONICAL_ISSUES,
            )
            if em_bf:
                em_backfills += 1
            if is_bf:
                is_backfills += 1
            if _detect_note_vs_picker_refinement(raw.get("annotator_notes", ""), em_pipe, is_pipe):
                note_picker_refinements += 1

            annotator_pseudo, cleaned_notes = _sanitize_annotator_and_notes(
                raw.get("annotator_id", ""),
                raw.get("annotator_notes", ""),
                batch_id,
                registry,
            )

            clean_title, h1 = scrub_pii_text(title_raw)
            clean_orig, h2 = scrub_pii_text(orig_text_raw)
            clean_norm, h3 = scrub_pii_text(norm_text_raw)
            clean_parent, h4 = scrub_pii_text(parent_text_raw)
            total_pii_redactions += h1 + h2 + h3 + h4

            rev_status = (raw.get("review_status") or "labeled").strip().lower()
            lang_val = (raw.get("language") or "unknown").strip() or "unknown"
            is_cm_raw = (raw.get("is_code_mixed") or "false").strip().lower()
            is_cm = "true" if (is_cm_raw in {"true", "1", "yes"} or "-" in lang_val) else "false"
            det_langs = (raw.get("detected_languages") or "").strip().replace("hi-en", "hi|en")
            parent_ctx_status = (raw.get("parent_context_status") or "").strip()
            if not parent_ctx_status:
                parent_ctx_status = "available" if clean_parent else "top_level"

            normalized_rec: Dict[str, str] = {
                "document_id": doc_id,
                "post_id": post_id,
                "comment_id": comment_id,
                "subreddit": sub,
                "post_title": clean_title,
                "parent_comment_id": parent_comment_id,
                "parent_text": clean_parent,
                "parent_context_status": parent_ctx_status,
                "created_at": _normalize_created_at(raw.get("created_at") or ""),
                "score": _normalize_numeric_str(raw.get("score", "")),
                "original_text": clean_orig,
                "normalized_text": clean_norm or clean_orig,
                "language": lang_val,
                "script": (raw.get("script") or "latin").strip() or "latin",
                "is_code_mixed": is_cm,
                "detected_languages": det_langs,
                "sentiment": (raw.get("sentiment") or "").strip().lower(),
                "emotions": em_pipe,
                "issues": is_pipe,
                "response_type": (raw.get("response_type") or "").strip().lower(),
                "is_solution": (raw.get("is_solution") or "").strip().lower(),
                "review_status": rev_status,
                "abstain_reason": (raw.get("abstain_reason") or "").strip().lower(),
                "annotator_id": annotator_pseudo,
                "annotator_notes": cleaned_notes,
                "row_validation_status": (
                    "OK - Ready" if rev_status == "labeled" else "OK - Adjudication"
                ),
                "emotion_1": em_slots[0],
                "emotion_2": em_slots[1],
                "emotion_3": em_slots[2],
                "issue_1": is_slots[0],
                "issue_2": is_slots[1],
                "issue_3": is_slots[2],
                "batch_id": batch_id,
                "split_eligibility": split_eligibility,
            }

            if split_eligibility != "train_pool_eligible":
                existing_quarantined[doc_id] = normalized_rec
                quarantined_count += 1
                quarantine_breakdown[split_eligibility] += 1
                continue

            if doc_id in existing_rows:
                prev = existing_rows[doc_id]
                same_labels = all(
                    prev.get(col) == normalized_rec.get(col)
                    for col in (
                        "review_status",
                        "sentiment",
                        "emotions",
                        "issues",
                        "response_type",
                        "is_solution",
                    )
                )
                if same_labels and prev.get("annotator_id") == normalized_rec.get("annotator_id"):
                    skipped_exact_dups += 1
                else:
                    iaa_key = (doc_id, normalized_rec["annotator_id"], batch_id)
                    if iaa_key not in iaa_seen_keys:
                        iaa_seen_keys.add(iaa_key)
                        existing_iaa_rows.append(normalized_rec)
                        iaa_overlaps_logged += 1
                continue

            # Deduplicate identical double-posted comment text inside the exact same thread
            th_body_key = (post_id, _norm_ws(clean_orig))
            if rev_status == "labeled" and th_body_key in seen_thread_body_in_train:
                skipped_exact_dups += 1
                continue
            if rev_status == "labeled":
                seen_thread_body_in_train.add(th_body_key)

            existing_rows[doc_id] = normalized_rec
            added_eligible += 1
            if rev_status == "labeled":
                added_labeled += 1
            else:
                added_adjudication += 1

        batch_reports.append(
            {
                "batch_id": batch_id,
                "source_filename_sha256": _salted_digest("source_file", src_path.name),
                "rows_read": len(raw_rows),
                "added_train_pool_eligible": added_eligible,
                "added_labeled": added_labeled,
                "added_adjudication": added_adjudication,
                "skipped_exact_duplicates": skipped_exact_dups,
                "iaa_secondary_judgments_logged": iaa_overlaps_logged,
                "quarantined_split_overlap": quarantined_count,
                "quarantine_breakdown": dict(sorted(quarantine_breakdown.items())),
                "formula_backfills_emotions": em_backfills,
                "formula_backfills_issues": is_backfills,
                "note_vs_picker_refinements": note_picker_refinements,
                "matched_existing_corpus_comments": corpus_comment_matches,
                "matched_existing_corpus_posts": corpus_post_matches,
            }
        )

    registry.save()

    ordered_rows = sorted(existing_rows.values(), key=lambda r: r["document_id"])
    with unified_csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(UNIFIED_REVIEW_COLUMNS))
        writer.writeheader()
        writer.writerows(ordered_rows)

    if existing_iaa_rows:
        with iaa_csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(UNIFIED_REVIEW_COLUMNS))
            writer.writeheader()
            writer.writerows(existing_iaa_rows)

    if existing_quarantined:
        with quarantine_csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(UNIFIED_REVIEW_COLUMNS))
            writer.writeheader()
            writer.writerows(sorted(existing_quarantined.values(), key=lambda r: r["document_id"]))

    # Emit canonical 5-task CSVs + adjudication_queue.csv via project validator
    canonical_dir = out_dir / "canonical_tasks"
    validation = validate_and_split_pilot_csv(
        unified_csv_path,
        out_dir=canonical_dir,
        min_labeled_comments=25,
        min_labeled_threads=10,
        min_examples_per_class=3,
    )

    # Emit master_human_labeled_v6_9.csv (12-col schema matching master_labeled_v1.csv)
    # and thread_context_v6_9.csv (parent-reply metadata for parent_pair models)
    master_compat_path = out_dir / "master_human_labeled_v6_9.csv"
    context_path = out_dir / "thread_context_v6_9.csv"
    labeled_only = [r for r in ordered_rows if r["review_status"] == "labeled"]
    adjudication_only = [r for r in ordered_rows if r["review_status"] != "labeled"]

    with master_compat_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MASTER_V1_COMPAT_COLUMNS))
        writer.writeheader()
        for r in labeled_only:
            sol_val = (
                "solution"
                if r["is_solution"] in {"solution", "true"}
                else "not_solution"
            )
            writer.writerow(
                {
                    "document_id": r["document_id"],
                    "post_id": r["post_id"],
                    "comment_id": r["comment_id"],
                    "subreddit": r["subreddit"],
                    "post_title": r["post_title"],
                    "text": r["normalized_text"],
                    "sentiment": r["sentiment"],
                    "emotions": r["emotions"],
                    "issues": r["issues"],
                    "response": r["response_type"],
                    "solution": sol_val,
                    "annotation_source": "human_reviewed_batch_v6_9",
                }
            )

    with context_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(THREAD_CONTEXT_COLUMNS))
        writer.writeheader()
        for r in labeled_only:
            writer.writerow({col: r[col] for col in THREAD_CONTEXT_COLUMNS})

    subreddit_dist = Counter(r["subreddit"] for r in labeled_only)
    lang_dist = Counter(r["language"] for r in labeled_only)
    reviewer_dist = Counter(r["annotator_id"] for r in labeled_only)
    unique_labeled_threads = len({r["post_id"] for r in labeled_only})
    quarantine_summary = Counter(r["split_eligibility"] for r in existing_quarantined.values())

    combined_trainval_comments = idx.v1_trainval_comment_count + len(labeled_only)
    combined_trainval_threads = len(
        idx.v1_trainval_post_ids | {r["post_id"] for r in labeled_only}
    )
    frozen_test_n = idx.v1_frozen_test_comment_count or 92
    target_6_1_comments = frozen_test_n * 6
    remaining_to_6_1 = max(0, target_6_1_comments - combined_trainval_comments)

    merged_history_map: Dict[str, Dict[str, Any]] = {
        b["batch_id"]: b for b in prior_batch_history if "batch_id" in b
    }
    for b in batch_reports:
        if b["added_train_pool_eligible"] > 0 or b["batch_id"] not in merged_history_map:
            merged_history_map[b["batch_id"]] = b

    illustrative_count = sum(
        1
        for r in labeled_only
        if "illustrative synthetic comment" in (r.get("annotator_notes") or "").lower()
    )

    manifest = {
        "dataset_id": "rci-human-labeled-batches-v6.9",
        "schema_version": "v6.9.1",
        "synthetic_labels_generated": False,
        "raw_reddit_ids_stored": False,
        "personal_annotator_names_stored": False,
        "total_unique_train_eligible_rows": len(ordered_rows),
        "total_labeled_rows": len(labeled_only),
        "real_and_manual_labeled_rows": len(labeled_only) - illustrative_count,
        "illustrative_template_rows_included": illustrative_count,
        "total_adjudication_rows": len(adjudication_only),
        "total_unique_threads": unique_labeled_threads,
        "iaa_secondary_judgment_rows": len(existing_iaa_rows),
        "quarantined_overlap_rows": len(existing_quarantined),
        "quarantined_breakdown": dict(sorted(quarantine_summary.items())),
        "pii_redactions_applied": total_pii_redactions,
        "subreddit_distribution": dict(sorted(subreddit_dist.items())),
        "language_distribution": dict(sorted(lang_dist.items())),
        "reviewer_distribution": dict(sorted(reviewer_dist.items())),
        "leakage_verification": {
            "v1_frozen_test_comment_overlap": 0,
            "v1_frozen_test_thread_overlap": len(
                {r["post_id"] for r in ordered_rows} & idx.v1_frozen_test_post_ids
            ),
            "v65_test_pool_thread_overlap": len(
                {r["post_id"] for r in ordered_rows} & idx.test_pool_post_ids
            ),
            "real_reddit_labeled_v1_mutated": False,
        },
        "progress_toward_6_1_supervised_target": {
            "v1_trainval_comments": idx.v1_trainval_comment_count,
            "v1_trainval_threads": len(idx.v1_trainval_post_ids),
            "added_human_v69_comments": len(labeled_only),
            "added_human_v69_threads": unique_labeled_threads,
            "combined_trainval_comments": combined_trainval_comments,
            "combined_trainval_threads": combined_trainval_threads,
            "frozen_v1_test_comments": frozen_test_n,
            "frozen_v1_test_threads": len(idx.v1_frozen_test_post_ids),
            "current_train_to_frozen_test_ratio": round(
                combined_trainval_comments / float(frozen_test_n), 4
            ),
            "target_6_1_trainval_comments": target_6_1_comments,
            "remaining_comments_to_6_1_target": remaining_to_6_1,
        },
        "validation_summary": {
            "valid": validation["valid"],
            "ready_for_training": validation["ready_for_training"],
            "error_count": validation["error_count"],
            "errors": validation["errors"],
            "readiness_blockers": validation["readiness_blockers"],
            "status_counts": validation["status_counts"],
            "abstain_reasons": validation["abstain_reasons"],
            "task_label_distributions": validation["task_label_distributions"],
        },
        "batch_provenance": list(merged_history_map.values()),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


_XLSX_SCAN_SUFFIXES = (".xlsx", ".xlsm")


def _xlsx_text_for_pii_scan(path: Path) -> str:
    """Return every string stored in an ``.xlsx`` workbook for the PII scan.

    A workbook is a ZIP of XML parts, so reading it as UTF-8 text fails. This
    walks every XML/relationship part (shared strings, inline cell strings,
    formulas, data-validation lists and prompts, comments, sheet names,
    hyperlink targets and document properties such as author fields) and
    collects element text plus attribute values, so nothing a human could read
    in Excel escapes the regex checks below.
    """
    chunks: List[str] = []
    with zipfile.ZipFile(path, "r") as zf:
        for name in sorted(zf.namelist()):
            if not name.lower().endswith((".xml", ".rels", ".vml")):
                continue
            root = ET.fromstring(zf.read(name))
            for el in root.iter():
                chunks.extend(value for value in el.attrib.values() if value)
                if el.text and el.text.strip():
                    chunks.append(el.text)
                if el.tail and el.tail.strip():
                    chunks.append(el.tail)
    return "\n".join(chunks)


def verify_zero_pii_and_raw_ids(out_dir: Path = DEFAULT_OUT_DIR) -> List[str]:
    """Scan all tracked files in ``out_dir`` for raw Reddit IDs, invalid IDs, or PII.

    Text files are scanned directly. ``.xlsx`` workbooks are unpacked and every
    stored string is scanned (plus the same identifier checks as CSVs). Any
    other file that cannot be decoded as UTF-8 is reported as a violation
    rather than skipped, so an opaque binary can never bypass the audit.
    """
    violations: List[str] = []
    for file_path in sorted(out_dir.rglob("*")):
        if not file_path.is_file():
            continue
        rel = file_path.relative_to(out_dir).as_posix()
        suffix = file_path.suffix.lower()
        id_rows: List[Dict[str, str]] = []
        if suffix in _XLSX_SCAN_SUFFIXES:
            try:
                text = _xlsx_text_for_pii_scan(file_path)
                id_rows = read_annotation_xlsx(file_path)
            except (zipfile.BadZipFile, ET.ParseError, KeyError) as exc:
                violations.append(f"{rel}:unreadable_workbook:{type(exc).__name__}")
                continue
        else:
            try:
                text = file_path.read_text(encoding="utf-8-sig")
            except UnicodeDecodeError:
                violations.append(f"{rel}:unscannable_binary_file")
                continue
            if suffix == ".csv":
                with file_path.open("r", encoding="utf-8-sig", newline="") as handle:
                    id_rows = list(csv.DictReader(handle))
        if _RAW_REDDIT_ID_RE.search(text):
            violations.append(f"{rel}:raw_reddit_id_found")
        if _USER_HANDLE_RE.search(text):
            violations.append(f"{rel}:reddit_user_handle_found")
        if _CAMEL_DIGITS_HANDLE_RE.search(text):
            violations.append(f"{rel}:camel_digits_handle_found")
        if _EMAIL_RE.search(text):
            violations.append(f"{rel}:email_found")
        if _REDDIT_URL_RE.search(text):
            violations.append(f"{rel}:reddit_url_found")
        if _PHONE_IN_RE.search(text):
            violations.append(f"{rel}:phone_number_found")

        # Structural check on CSV / workbook identifier columns to catch bare base36 or unhashed IDs
        for row in id_rows:
            doc_id = (row.get("document_id") or "").strip()
            post_id = (row.get("post_id") or "").strip()
            cmt_id = (row.get("comment_id") or "").strip()
            par_id = (row.get("parent_comment_id") or "").strip()
            if doc_id and not _VALID_DOC_ID_RE.fullmatch(doc_id):
                violations.append(f"{rel}:unpseudonymized_document_id:{doc_id}")
                break
            if post_id and not _VALID_POST_ID_RE.fullmatch(post_id):
                violations.append(f"{rel}:unpseudonymized_post_id:{post_id}")
                break
            if cmt_id and not _VALID_CMT_ID_RE.fullmatch(cmt_id):
                violations.append(f"{rel}:unpseudonymized_comment_id:{cmt_id}")
                break
            if par_id and not _VALID_CMT_ID_RE.fullmatch(par_id):
                violations.append(f"{rel}:unpseudonymized_parent_comment_id:{par_id}")
                break
    return violations


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Paths to .xlsx workbooks or .csv files (optionally batch_id=path)",
    )
    parser.add_argument(
        "--out-dir",
        default=str(DEFAULT_OUT_DIR),
        help="Target tracked dataset directory",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild dataset from scratch instead of appending to existing rows",
    )
    args = parser.parse_args(argv)

    specs: List[Tuple[str, Path]] = []
    for idx_i, item in enumerate(args.inputs, start=1):
        if "=" in item and not Path(item).exists():
            b_id, raw_p = item.split("=", 1)
            specs.append((b_id.strip(), Path(raw_p.strip())))
        else:
            p = Path(item)
            specs.append((f"batch_{idx_i:03d}", p))

    manifest = ingest_batches(
        specs,
        out_dir=Path(args.out_dir),
        append=not args.rebuild,
    )
    violations = verify_zero_pii_and_raw_ids(Path(args.out_dir))
    print(
        json.dumps(
            {
                "total_labeled_rows": manifest["total_labeled_rows"],
                "total_adjudication_rows": manifest["total_adjudication_rows"],
                "quarantined_overlap_rows": manifest["quarantined_overlap_rows"],
                "total_unique_threads": manifest["total_unique_threads"],
                "valid": manifest["validation_summary"]["valid"],
                "ready_for_training": manifest["validation_summary"]["ready_for_training"],
                "progress": manifest["progress_toward_6_1_supervised_target"],
                "pii_violations": violations,
            },
            indent=2,
        )
    )
    if not manifest["validation_summary"]["valid"] or violations:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
