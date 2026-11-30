"""V6.9 Tests — Incremental Human Annotation Workbook/CSV Intake, Zero-PII & Split Isolation."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.ingest_human_annotation_batches import (  # noqa: E402
    CorpusAndSplitIndex,
    DEFAULT_OUT_DIR,
    ingest_batches,
    read_annotation_xlsx,
    verify_zero_pii_and_raw_ids,
)
from backend.validate_pilot_annotations import validate_and_split_pilot_csv  # noqa: E402


def _write_minimal_xlsx(path: Path, sheets: dict[str, list[list[str]]]) -> None:
    """Build a valid minimal OpenXML .xlsx archive in pure Python stdlib for testing."""
    content_types = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
        '  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>',
        '  <Default Extension="xml" ContentType="application/xml"/>',
        '  <Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
    ]
    wb_sheets = []
    wb_rels = []
    sheet_xmls: dict[str, str] = {}

    for idx, (sname, rows) in enumerate(sheets.items(), start=1):
        part = f"worksheets/sheet{idx}.xml"
        rid = f"rId{idx}"
        content_types.append(
            f'  <Override PartName="/xl/{part}" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        )
        wb_sheets.append(f'    <sheet name="{sname}" sheetId="{idx}" r:id="{rid}"/>')
        wb_rels.append(
            f'  <Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="{part}"/>'
        )
        row_xml = []
        for r_i, r_vals in enumerate(rows, start=1):
            cells = []
            for c_i, val in enumerate(r_vals):
                # Column letter A..AF
                col_str = ""
                n = c_i + 1
                while n > 0:
                    n, rem = divmod(n - 1, 26)
                    col_str = chr(ord("A") + rem) + col_str
                esc = (
                    str(val)
                    .replace("&", "&amp;")
                    .replace("<", "&lt;")
                    .replace(">", "&gt;")
                )
                cells.append(
                    f'<c r="{col_str}{r_i}" t="inlineStr"><is><t>{esc}</t></is></c>'
                )
            row_xml.append(f'    <row r="{r_i}">{"".join(cells)}</row>')
        sheet_xmls[f"xl/{part}"] = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">\n'
            f'  <sheetData>\n{chr(10).join(row_xml)}\n  </sheetData>\n'
            "</worksheet>"
        )

    content_types.append("</Types>")
    wb_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">\n'
        f'  <sheets>\n{chr(10).join(wb_sheets)}\n  </sheets>\n'
        "</workbook>"
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        f'{chr(10).join(wb_rels)}\n'
        "</Relationships>"
    )

    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", "\n".join(content_types))
        zf.writestr("xl/workbook.xml", wb_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", rels_xml)
        for arc_name, body in sheet_xmls.items():
            zf.writestr(arc_name, body)


def test_tracked_v69_human_batches_valid_leak_free_and_zero_pii() -> None:
    assert DEFAULT_OUT_DIR.is_dir(), "Expected tracked human_labeled_batches_v6_9 directory"
    manifest = json.loads((DEFAULT_OUT_DIR / "intake_manifest.json").read_text(encoding="utf-8"))
    assert manifest["synthetic_labels_generated"] is False
    assert manifest["raw_reddit_ids_stored"] is False
    assert manifest["personal_annotator_names_stored"] is False
    assert manifest["total_labeled_rows"] >= 508
    assert manifest["total_adjudication_rows"] >= 36
    assert manifest["quarantined_overlap_rows"] >= 105
    assert manifest["total_unique_threads"] >= 291
    assert manifest["validation_summary"]["valid"] is True
    assert manifest["validation_summary"]["ready_for_training"] is True
    assert manifest["validation_summary"]["error_count"] == 0

    leak = manifest["leakage_verification"]
    assert leak["v1_frozen_test_comment_overlap"] == 0
    assert leak["v1_frozen_test_thread_overlap"] == 0
    assert leak["v65_test_pool_thread_overlap"] == 0
    assert leak["real_reddit_labeled_v1_mutated"] is False

    prog = manifest["progress_toward_6_1_supervised_target"]
    assert prog["v1_trainval_comments"] == 367
    assert prog["frozen_v1_test_comments"] == 92
    assert prog["combined_trainval_comments"] == 367 + manifest["total_labeled_rows"]
    assert prog["current_train_to_frozen_test_ratio"] >= 9.5

    violations = verify_zero_pii_and_raw_ids(DEFAULT_OUT_DIR)
    assert violations == [], f"Unexpected PII or raw Reddit IDs: {violations}"

    # Verify zero personal annotator first names or bare handles leaked into tracked files
    for p in DEFAULT_OUT_DIR.rglob("*"):
        if p.is_file():
            txt = p.read_text(encoding="utf-8-sig").lower()
            assert "livaansh" not in txt
            assert "apurv" not in txt
            assert "prakhar" not in txt
            assert "claude_draft" not in txt
            assert "bigzombie2232" not in txt
            assert not re.search(r"\bt[13]_[a-z0-9]{4,12}\b", txt)

    # Re-validate unified_human_review.csv directly with canonical pilot validator
    val = validate_and_split_pilot_csv(
        DEFAULT_OUT_DIR / "unified_human_review.csv",
        out_dir=None,
        min_labeled_comments=25,
        min_labeled_threads=10,
        min_examples_per_class=3,
    )
    assert val["valid"] is True
    assert val["ready_for_training"] is True
    assert val["labeled_comments"] == manifest["total_labeled_rows"]

    # Master V1-compatible CSV must match exact 12-column schema
    with (DEFAULT_OUT_DIR / "master_human_labeled_v6_9.csv").open(
        "r", encoding="utf-8", newline=""
    ) as f:
        m_rows = list(csv.DictReader(f))
    assert len(m_rows) == manifest["total_labeled_rows"]
    assert list(m_rows[0].keys()) == [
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
    ]


def test_incremental_xlsx_formula_backfill_dedup_iaa_and_quarantine(tmp_path: Path) -> None:
    idx = CorpusAndSplitIndex(ROOT)
    frozen_test_pid = sorted(idx.v1_frozen_test_post_ids)[0]

    header_30 = [
        "document_id", "post_id", "comment_id", "subreddit", "post_title",
        "parent_comment_id", "parent_text", "parent_context_status", "created_at", "score",
        "original_text", "normalized_text", "language", "script", "is_code_mixed",
        "detected_languages", "sentiment", "emotions", "issues", "response_type",
        "is_solution", "review_status", "abstain_reason", "annotator_notes",
        "emotion_1", "emotion_2", "emotion_3", "issue_1", "issue_2", "issue_3",
    ]

    wb1 = tmp_path / "batch_a.xlsx"
    _write_minimal_xlsx(
        wb1,
        {
            "03_Worked_Examples": [
                header_30,
                ["ex-001", "t3_ex1", "t1_ex1", "MBAIndia", "Ex", "", "", "top_level", "2026-01-01", "1",
                 "Example text", "Example text", "en", "latin", "false", "en",
                 "positive", "hope", "placements", "opinion", "not_solution", "labeled", "", "",
                 "hope", "", "", "placements", "", ""],
            ],
            "02_Annotation_Sheet": [
                header_30,
                # Row 1: blank emotions/issues formula cells -> backfilled from emotion_1..3 & issue_1..3 + PII scrubbed
                ["t1_abc1234", "t3_xyz9876", "t1_abc1234", "CATpreparation", "IIM fee refund query",
                 "t1_par5555", "Ask u/somehandle at test@example.com", "available", "2026-01-02T00:00:00Z", "5.0",
                 "Contact admissions on https://www.reddit.com/r/CATpreparation/comments/xyz9876/test/",
                 "Contact admissions on https://www.reddit.com/r/CATpreparation/comments/xyz9876/test/",
                 "en", "latin", "false", "en",
                 "neutral", "", "", "solution", "solution", "labeled", "",
                 "AI-assisted annotation reviewed by TestPerson",
                 "hope", "confidence", "", "financial_concerns", "administrative_communication", ""],
                # Row 2: synthetic collision with frozen V1 test post_id -> must be quarantined!
                ["t1_leak999", frozen_test_pid, "t1_leak999", "MBAIndia", "Frozen thread title",
                 "", "", "top_level", "2026-01-02T00:00:00Z", "1",
                 "Unique comment text on a frozen test thread",
                 "Unique comment text on a frozen test thread",
                 "en", "latin", "false", "en",
                 "negative", "stress", "placements", "opinion", "not_solution", "labeled", "",
                 "Annotation rationale", "stress", "", "", "placements", "", ""],
            ],
        },
    )
    # Give Row 2 the exact post title of frozen_test_pid so post_index matches frozen_test_pid
    for (sub_k, title_k), (_, pid_val) in idx.post_index.items():
        if pid_val == frozen_test_pid:
            _write_minimal_xlsx(
                wb1,
                {
                    "03_Worked_Examples": [header_30, ["ex-001"] + [""] * 29],
                    "02_Annotation_Sheet": [
                        header_30,
                        [
                            "t1_abc1234", "t3_xyz9876", "t1_abc1234", "CATpreparation", "Brand new IIM thread title 2026",
                            "t1_par5555", "Ask u/somehandle at test@example.com", "available", "2026-01-02T00:00:00Z", "5.0",
                            "Contact admissions on https://www.reddit.com/r/CATpreparation/comments/xyz9876/test/",
                            "Contact admissions on https://www.reddit.com/r/CATpreparation/comments/xyz9876/test/",
                            "en", "latin", "false", "en",
                            "neutral", "", "", "solution", "solution", "labeled", "",
                            "AI-assisted annotation reviewed by TestPerson",
                            "hope", "confidence", "", "financial_concerns", "administrative_communication", "",
                        ],
                        [
                            "t1_leak999", "t3_leakpost", "t1_leak999", sub_k, title_k,
                            "", "", "top_level", "2026-01-02T00:00:00Z", "1",
                            "Completely new text posted inside a frozen test thread",
                            "Completely new text posted inside a frozen test thread",
                            "en", "latin", "false", "en",
                            "negative", "stress", "placements", "opinion", "not_solution", "labeled", "",
                            "Annotation rationale", "stress", "", "", "placements", "", "",
                        ],
                    ],
                },
            )
            break

    parsed = read_annotation_xlsx(wb1)
    assert len(parsed) == 2  # ex-001 skipped automatically

    out = tmp_path / "out_v69"
    m1 = ingest_batches([("batch_t1", wb1)], out_dir=out, append=True, corpus_index=idx)
    assert m1["total_labeled_rows"] == 1
    assert m1["quarantined_overlap_rows"] == 1
    assert verify_zero_pii_and_raw_ids(out) == []

    rows_after_1 = list(csv.DictReader((out / "unified_human_review.csv").open(encoding="utf-8-sig")))
    assert rows_after_1[0]["emotions"] == "confidence|hope"
    assert rows_after_1[0]["issues"] == "administrative_communication|financial_concerns"
    assert rows_after_1[0]["score"] == "5"
    assert "testperson" not in rows_after_1[0]["annotator_notes"].lower()
    assert rows_after_1[0]["parent_comment_id"].startswith("cmt_hb_")

    # Re-ingesting identical workbook is 100% idempotent
    m2 = ingest_batches([("batch_t1", wb1)], out_dir=out, append=True, corpus_index=idx)
    assert m2["total_labeled_rows"] == 1
    assert m2["iaa_secondary_judgment_rows"] == 0

    # Ingesting a second reviewer with a different judgment logs an IAA overlap pair without duplicating train rows
    wb2 = tmp_path / "batch_b.xlsx"
    _write_minimal_xlsx(
        wb2,
        {
            "02_Annotation_Sheet": [
                header_30,
                [
                    "t1_abc1234", "t3_xyz9876", "t1_abc1234", "CATpreparation", "Brand new IIM thread title 2026",
                    "t1_par5555", "Ask colleague", "available", "2026-01-02T00:00:00Z", "5",
                    "Contact admissions on portal",
                    "Contact admissions on portal",
                    "en", "latin", "false", "en",
                    "positive", "hope", "financial_concerns", "advice", "not_solution", "labeled", "",
                    "AI-assisted annotation reviewed by SecondPerson",
                    "hope", "", "", "financial_concerns", "", "",
                ],
            ]
        },
    )
    m3 = ingest_batches([("batch_t2", wb2)], out_dir=out, append=True, corpus_index=idx)
    assert m3["total_labeled_rows"] == 1
    assert m3["iaa_secondary_judgment_rows"] == 1
    assert (out / "iaa_overlap_pairs.csv").is_file()
    assert verify_zero_pii_and_raw_ids(out) == []
