"""V6.9 Test-V2 blind package invariants (held-out, leak-free, blind, template-intact)."""

from __future__ import annotations

import csv
import json
import re
import sys
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.ingest_human_annotation_batches import (  # noqa: E402
    read_annotation_xlsx,
    verify_zero_pii_and_raw_ids,
)
from ml.evaluation.annotation_reliability import verify_blind_sheet  # noqa: E402

PKG = ROOT / "data" / "annotations" / "v6_9_test_v2_package"


def _rows() -> list[dict[str, str]]:
    with (PKG / "test_v2_blind_25.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def test_test_v2_manifest_and_split_isolation() -> None:
    manifest = json.loads((PKG / "test_v2_manifest.json").read_text(encoding="utf-8"))
    assert manifest["role"] == "held_out_test_v2"
    assert manifest["synthetic_labels_generated"] is False
    assert manifest["model_predictions_included"] is False
    assert manifest["n_items"] == 25 and manifest["n_threads"] == 25
    assert all(v == 0 for k, v in manifest["leakage_checks"].items() if k != "all_threads_in_v65_test_pool")

    spl = json.loads((ROOT / "data" / "corpus_v6_5" / "corpus_split_6_1_manifest.json").read_text(encoding="utf-8"))
    test_pool, train_pool = set(spl["test_post_ids"]), set(spl["train_post_ids"])
    rows = _rows()
    pids = {r["post_id"] for r in rows}
    assert len(rows) == 25 and len(pids) == 25
    assert pids <= test_pool and not (pids & train_pool)
    assert pids == set(manifest["post_ids"])

    # Zero overlap with every supervised / quarantined V6.9 thread
    v69 = ROOT / "data" / "annotations" / "human_labeled_batches_v6_9"
    for fname in ("unified_human_review.csv", "quarantined_rows.csv"):
        with (v69 / fname).open("r", encoding="utf-8-sig", newline="") as fh:
            assert not (pids & {r["post_id"] for r in csv.DictReader(fh)})


def test_test_v2_sheet_is_blind_and_pii_free() -> None:
    rows = _rows()
    ok, errs = verify_blind_sheet(rows)
    assert ok, errs
    for r in rows:
        assert r["document_id"] == f"doc-{r['comment_id']}"
        assert r["original_text"].strip() and r["normalized_text"].strip()
    assert verify_zero_pii_and_raw_ids(PKG) == []


def test_test_v2_xlsx_keeps_template_validation_and_roundtrips() -> None:
    xlsx = PKG / "test_v2_blind_25.xlsx"
    with zipfile.ZipFile(xlsx) as zf:
        for name in zf.namelist():
            if name.endswith(".xml") or name.endswith(".rels"):
                ET.fromstring(zf.read(name))  # every part must be well-formed XML
        sheet = zf.read("xl/worksheets/sheet2.xml").decode("utf-8")
    assert sheet.count("<dataValidation ") >= 11
    assert re.search(r'<c r="Z2" s="\d+"><f>', sheet), "row validation formula missing"
    parsed = read_annotation_xlsx(xlsx)
    assert [r["document_id"] for r in parsed] == [r["document_id"] for r in _rows()]
    assert all(not r.get("sentiment") and not r.get("response_type") for r in parsed)
