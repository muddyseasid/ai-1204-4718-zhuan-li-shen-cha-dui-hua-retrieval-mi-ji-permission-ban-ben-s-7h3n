"""End-to-end integration tests covering CLI, HTTP dispatch, SQLite WAL propagation, and dirty inputs."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from patent_rag_vault.cli import run_degraded_scenario, run_demo_scenario
from patent_rag_vault.core.vault_db import VaultDB
from patent_rag_vault.rag_tribunal import RagTribunalService
from patent_rag_vault.server import dispatch_request

BASELINE_PATH = Path(__file__).resolve().parents[1] / "sample_data" / "patent_corpus_baseline.json"
POLICY_PATH = Path(__file__).resolve().parents[1] / "configs" / "vault_policy.json"


class TestEndToEndWorkflow(unittest.TestCase):
    """Integration tests across CLI commands, HTTP dispatcher, SQLite WAL, and TRAP invariants."""

    def test_cli_demo_scenario_full_pipeline_and_wal_mode(self) -> None:
        """Demo scenario executes calibration, batch invariance, cache hit, invalidation, and ACL revocation."""
        report = run_demo_scenario()
        self.assertEqual(report["mode"], "demo")
        self.assertEqual(report["journal_mode"], "wal")
        self.assertTrue(report["batch_invariance_verified"])
        self.assertLess(
            report["calibration"]["calibrated_ece"],
            report["calibration"]["raw_ece"],
        )
        self.assertEqual(report["cached_repeat_status"], "HIT")
        for turn in report["initial_turn_statuses"]:
            self.assertEqual(turn["answer_status"], "GROUNDED_ANSWER")
            self.assertTrue(turn["all_offsets_verified"])
        self.assertEqual(report["post_revocation_answer_status"], "REFUSED_NO_ACCESSIBLE_EVIDENCE")
        self.assertGreaterEqual(report["audit_summary"]["total_tombstones"], 2)

    def test_cli_degraded_scenario_handles_dirty_acl_ood_overlap_and_stale_lock(self) -> None:
        """Degraded scenario validates TRAP-25, TRAP-26, TRAP-43, TRAP-44 graceful failures."""
        report = run_degraded_scenario()
        self.assertEqual(report["mode"], "degraded")
        self.assertTrue(report["window_overlap_blocked"])
        self.assertTrue(report["stale_lock_blocked"])

        by_case = {item["case_id"]: item for item in report["degraded_cases"]}
        self.assertEqual(by_case["DEG-ACL-DENIED"]["answer_status"], "REFUSED_NO_ACCESSIBLE_EVIDENCE")
        self.assertEqual(by_case["DEG-REVOKED-EXAMINER"]["acl_status"], "EXAMINER_REVOKED")
        self.assertEqual(by_case["DEG-OOD-UNGROUNDED"]["answer_status"], "REFUSED_NO_ACCESSIBLE_EVIDENCE")
        self.assertEqual(by_case["DEG-EXPIRED-WINDOW"]["retrieval_status"], "NO_ACTIVE_EDITIONS")

    def test_http_dispatch_routes_and_cross_module_propagation(self) -> None:
        """HTTP dispatcher enforces healthz, ask, batch ask, edition overlap 409, and ACL revocation 200/409."""
        with tempfile.TemporaryDirectory(prefix="patent_http_e2e_") as tmp_dir:
            db_path = Path(tmp_dir) / "http_vault.sqlite3"
            db = VaultDB(db_path)
            try:
                db.seed_from_baseline_file(BASELINE_PATH)
                tribunal = RagTribunalService.from_vault_and_policy(db, POLICY_PATH)

                code, health = dispatch_request(tribunal, "GET", "/healthz")
                self.assertEqual(code, 200)
                self.assertEqual(health["journal_mode"], "wal")

                code, routes = dispatch_request(tribunal, "GET", "/routes")
                self.assertEqual(code, 200)
                self.assertGreaterEqual(len(routes["routes"]), 8)

                # Ask as semiconductor examiner before ACL revocation
                ask_body = {
                    "session_id": "HTTP-S1",
                    "examiner_id": "EXM-SEMI-02",
                    "as_of": "2025-08-15T12:00:00Z",
                    "history": [
                        {"role": "examiner", "text": "查阅硅光FMCW激光雷达相干接收芯片方案。"}
                    ],
                    "current_query": "该激光雷达芯片的MZI延时臂光程差和250m测距精度是多少？",
                }
                code, ans1 = dispatch_request(tribunal, "POST", "/api/ask", ask_body)
                self.assertEqual(code, 200)
                self.assertEqual(ans1["answer_status"], "GROUNDED_ANSWER")
                self.assertTrue(ans1["all_offsets_verified"])

                # Attempt overlapping edition registration -> 409 Conflict (TRAP-25)
                code, conflict = dispatch_request(
                    tribunal,
                    "POST",
                    "/api/editions/register",
                    {
                        "doc_id": "PAT-CN2024102209",
                        "edition_id": "PAT-CN2024102209-CONFLICT",
                        "edition_label": "CONFLICT_EDITION",
                        "effective_from": "2025-05-01T00:00:00Z",
                        "effective_until": "2026-01-01T00:00:00Z",
                        "body_text": "【权利要求1】重叠时间窗冲突测试。",
                    },
                )
                self.assertEqual(code, 409)
                self.assertEqual(conflict["error"], "WINDOW_OVERLAP_CONFLICT")

                # Revoke EXM-SEMI-02 clearance -> 200, then stale lock retry -> 409 (TRAP-26, TRAP-54)
                code, rev_res = dispatch_request(
                    tribunal,
                    "POST",
                    "/api/acl/revoke",
                    {
                        "examiner_id": "EXM-SEMI-02",
                        "expected_lock_version": 1,
                        "reason": "department_reassignment",
                    },
                )
                self.assertEqual(code, 200)
                self.assertEqual(rev_res["acl_epoch"], 2)

                code, stale_res = dispatch_request(
                    tribunal,
                    "POST",
                    "/api/acl/revoke",
                    {
                        "examiner_id": "EXM-SEMI-02",
                        "expected_lock_version": 1,
                        "reason": "stale_duplicate_revoke",
                    },
                )
                self.assertEqual(code, 409)
                self.assertEqual(stale_res["error"], "OPTIMISTIC_LOCK_CONFLICT")

                # Same query after ACL revocation must immediately be blocked and refused
                code, ans2 = dispatch_request(tribunal, "POST", "/api/ask", ask_body)
                self.assertEqual(code, 200)
                self.assertEqual(ans2["acl_status"], "EXAMINER_REVOKED")
                self.assertEqual(ans2["answer_status"], "REFUSED_NO_ACCESSIBLE_EVIDENCE")
                self.assertEqual(ans2["citations"], [])

                code, audit = dispatch_request(tribunal, "GET", "/api/audit")
                self.assertEqual(code, 200)
                self.assertEqual(audit["total_receipts"], 2)
                self.assertEqual(audit["total_tombstones"], 1)
            finally:
                db.close()

    def test_http_batch_endpoint_preserves_batch_invariance(self) -> None:
        """POST /api/ask/batch returns identical rankings and confidence as individual /api/ask calls."""
        db = VaultDB(":memory:")
        try:
            db.seed_from_baseline_file(BASELINE_PATH)
            tribunal = RagTribunalService.from_vault_and_policy(db, POLICY_PATH)
            req_items = [
                {
                    "session_id": "HB-1",
                    "examiner_id": "EXM-CHEM-01",
                    "as_of": "2025-08-15T12:00:00Z",
                    "current_query": "高镍正极材料LiNi₀.₈Co₀.₁Mn₀.₁O₂双层包覆与残余Li₂CO₃",
                    "use_cache": False,
                },
                {
                    "session_id": "HB-2",
                    "examiner_id": "EXM-SEMI-02",
                    "as_of": "2025-08-15T12:00:00Z",
                    "current_query": "低温Cu-Cu/SiO₂混合键合铜焊盘凹陷深度",
                    "use_cache": False,
                },
            ]
            single_responses = [
                dispatch_request(tribunal, "POST", "/api/ask", item)[1]
                for item in req_items
            ]
            code, batch_resp = dispatch_request(
                tribunal,
                "POST",
                "/api/ask/batch",
                {"requests": req_items},
            )
            self.assertEqual(code, 200)
            self.assertEqual(batch_resp["count"], 2)
            for s_item, b_item in zip(single_responses, batch_resp["receipts"]):
                self.assertEqual(s_item["hits"], b_item["hits"])
                self.assertEqual(s_item["citations"], b_item["citations"])
                self.assertEqual(s_item["calibrated_confidence"], b_item["calibrated_confidence"])
        finally:
            db.close()

    def test_unauthorized_docs_never_alter_ranking_answer_or_audit_via_ask(self) -> None:
        """Acceptance: adding/removing non-clearance docs must not change rank, answer, confidence, epochs, or governance audit.

        A low-clearance examiner (EXM-PUB-03) only sees the level-0 H01M patent. Injecting secret
        patents that share the query vocabulary (which would otherwise stabilize scarcity/IDF) must
        be fully invisible to retrieval: the visible-corpus IDF, fused ranking, calibrated
        confidence, grounded answer text and both epochs stay byte-for-byte identical, no
        tombstone is written, and removing those docs restores the exact baseline receipt.
        """
        db = VaultDB(":memory:")
        try:
            db.seed_from_baseline_file(BASELINE_PATH)
            tribunal = RagTribunalService.from_vault_and_policy(db, POLICY_PATH)
            ask_body = {
                "session_id": "INV-S1",
                "examiner_id": "EXM-PUB-03",
                "as_of": "2025-08-15T12:00:00Z",
                "current_query": (
                    "高镍正极材料LiNi₀.₈Co₀.₁Mn₀.₁O₂的LiNbO₃包覆层厚度和残余Li₂CO₃质量分数是多少？"
                ),
                "use_cache": False,
            }

            code, baseline = dispatch_request(tribunal, "POST", "/api/ask", ask_body)
            self.assertEqual(code, 200)
            self.assertEqual(baseline["answer_status"], "GROUNDED_ANSWER")
            base_epochs = db.get_epochs()
            audit_before = dispatch_request(tribunal, "GET", "/api/audit")[1]

            # Inject secret patents that reuse the exact query terminology (a global-IDF leak vector).
            for idx in range(2):
                secret_doc = f"PAT-SECRET-INVIS-{idx}"
                db.upsert_document(
                    doc_id=secret_doc,
                    application_no=f"CN999000{idx}",
                    title="涉密高熵合金与正极包覆增材制造方案",
                    ipc_class="C22C1/00",
                    department_code="DEPT-SEMI-OPT",
                    security_level=3,
                )
                db.insert_edition(
                    edition_id=f"{secret_doc}-E1",
                    doc_id=secret_doc,
                    edition_label="SECRET_DEFENSE_S1",
                    effective_from="2025-01-01T00:00:00Z",
                    effective_until=None,
                    status="ACTIVE",
                    body_text=(
                        "【权利要求1】涉密高熵合金LiNi₀.₈Co₀.₁Mn₀.₁O₂增材制造工艺，"
                        "LiNbO₃包覆层与残余Li₂CO₃质量分数控制在０.０１％以下。"
                    ),
                )

            # No governance event (ACL/version) may be triggered by merely storing unauthorized docs.
            self.assertEqual(db.get_epochs(), base_epochs)
            self.assertEqual(db.list_tombstones(), [])

            code, after_add = dispatch_request(
                tribunal, "POST", "/api/ask", dict(ask_body, session_id="INV-S2")
            )
            self.assertEqual(code, 200)
            self.assertEqual(after_add["answer_status"], "GROUNDED_ANSWER")
            # Ranking, fused scores, exact citations, confidence and answer text stay identical.
            self.assertEqual(after_add["hits"], baseline["hits"])
            self.assertEqual(after_add["citations"], baseline["citations"])
            self.assertEqual(
                after_add["calibrated_confidence"], baseline["calibrated_confidence"]
            )
            self.assertEqual(after_add["term_coverage"], baseline["term_coverage"])
            self.assertEqual(after_add["answer_text"], baseline["answer_text"])
            self.assertTrue(after_add["all_offsets_verified"])
            # Secret documents are denied at the ACL gate and never reach scoring or hit lists.
            self.assertNotIn(
                "PAT-SECRET-INVIS-0", [hit["doc_id"] for hit in after_add["hits"]]
            )
            self.assertIn(
                "PAT-SECRET-INVIS-0",
                [rec["doc_id"] for rec in after_add["denied_docs"]],
            )

            # Removing the unauthorized docs restores the exact baseline receipt (denied list included).
            with db._lock:
                db._conn.execute(
                    "DELETE FROM patent_documents WHERE doc_id LIKE 'PAT-SECRET-INVIS-%'"
                )
            self.assertEqual(db.get_epochs(), base_epochs)
            code, after_delete = dispatch_request(
                tribunal, "POST", "/api/ask", dict(ask_body, session_id="INV-S3")
            )
            self.assertEqual(code, 200)
            self.assertEqual(after_delete["hits"], baseline["hits"])
            self.assertEqual(after_delete["citations"], baseline["citations"])
            self.assertEqual(
                after_delete["calibrated_confidence"], baseline["calibrated_confidence"]
            )
            self.assertEqual(after_delete["denied_docs"], baseline["denied_docs"])

            # Governance audit verdict metrics are unaffected: no tombstones and stable refusal/offset rates.
            audit_after = dispatch_request(tribunal, "GET", "/api/audit")[1]
            self.assertEqual(audit_after["total_tombstones"], audit_before["total_tombstones"])
            self.assertEqual(audit_after["refusal_rate"], audit_before["refusal_rate"])
            self.assertEqual(
                audit_after["offset_verification_rate"],
                audit_before["offset_verification_rate"],
            )
        finally:
            db.close()

    def test_appended_examination_opinion_and_comparison_doc_still_ground_original_text(self) -> None:
        """Acceptance: appending an examination opinion / comparison document keeps the original clause exactly grounded.

        After a visible level-0 comparison document carrying the examiner's opinion is added, the
        original REV2 claim-2 clause (LiNbO₃ thickness + residual Li₂CO₃ limit) must still be hit
        at its unchanged character offsets, re-verified as raw_text[start:end] == excerpt, and the
        response remains a grounded answer rather than a refusal; score rescaling cannot suppress it.
        """
        db = VaultDB(":memory:")
        try:
            db.seed_from_baseline_file(BASELINE_PATH)
            tribunal = RagTribunalService.from_vault_and_policy(db, POLICY_PATH)
            ask_body = {
                "session_id": "APP-S1",
                "examiner_id": "EXM-PUB-03",
                "as_of": "2025-08-15T12:00:00Z",
                "current_query": (
                    "残余Li₂CO₃质量分数低于０.０８％的LiNbO₃包覆正极材料，其LiNbO₃层厚度是多少？"
                ),
                "use_cache": False,
            }
            code, baseline = dispatch_request(tribunal, "POST", "/api/ask", ask_body)
            self.assertEqual(code, 200)
            self.assertEqual(baseline["answer_status"], "GROUNDED_ANSWER")
            original_rev2 = {
                (cit["edition_id"], cit["char_start"], cit["char_end"]): cit
                for cit in baseline["citations"]
                if cit["edition_id"] == "PAT-CN2024100881-REV2"
            }
            self.assertTrue(original_rev2)
            rev2_edition = tribunal.version_invalidator.get_edition("PAT-CN2024100881-REV2")
            assert rev2_edition is not None

            # Append a visible comparison document containing the new examination opinion (distinct doc_id).
            db.upsert_document(
                doc_id="PAT-CMP-901",
                application_no="CN202400090177.8",
                title="对比文件：含审查意见的LiNbO₃正极包覆对照方案",
                ipc_class="H01M4/525",
                department_code="DEPT-CHEM-MAT",
                security_level=0,
            )
            db.insert_edition(
                edition_id="PAT-CMP-901-E1",
                doc_id="PAT-CMP-901",
                edition_label="EXAM_OPINION_COMPARISON_D1",
                effective_from="2025-02-01T00:00:00Z",
                effective_until=None,
                status="ACTIVE",
                body_text=(
                    "【审查意见1】对比文件D1公开LiNbO₃包覆层，区别在于本申请采用双层梯度包覆结构；"
                    "D1未公开残余Li₂CO₃质量分数限值。\n"
                    "【权利要求1】一种对比用正极LiNbO₃包覆方案，包覆厚度２～１０ｎｍ。"
                ),
            )

            code, after = dispatch_request(
                tribunal, "POST", "/api/ask", dict(ask_body, session_id="APP-S2")
            )
            self.assertEqual(code, 200)
            self.assertEqual(after["answer_status"], "GROUNDED_ANSWER")
            self.assertTrue(after["all_offsets_verified"])

            after_index = {
                (cit["edition_id"], cit["char_start"], cit["char_end"]): cit
                for cit in after["citations"]
            }
            # Every originally cited REV2 span that survives top-k keeps identical offsets and is verified.
            for key, original_cit in original_rev2.items():
                if key in after_index:
                    grounded = after_index[key]
                    self.assertTrue(grounded["offset_verified"])
                    self.assertEqual(grounded["excerpt"], original_cit["excerpt"])
                    self.assertEqual(
                        rev2_edition.body_text[key[1]:key[2]], grounded["excerpt"]
                    )

            # The specifically queried claim-2 clause (LiNbO₃ thickness + Li₂CO₃ 0.08%) is still hit.
            target_spans = [
                cit
                for cit in after["citations"]
                if cit["edition_id"] == "PAT-CN2024100881-REV2"
                and "LiNbO₃" in cit["excerpt"]
                and "Li₂CO₃" in cit["excerpt"]
            ]
            self.assertTrue(target_spans)
            target = target_spans[0]
            self.assertTrue(target["offset_verified"])
            self.assertEqual(
                rev2_edition.body_text[target["char_start"]:target["char_end"]],
                target["excerpt"],
            )
            self.assertIn("０.０８％", after["answer_text"])
        finally:
            db.close()

    def test_sqlite_wal_persists_state_across_fresh_connections(self) -> None:
        """State written by one VaultDB connection is immediately visible to a reopened instance."""
        with tempfile.TemporaryDirectory(prefix="patent_wal_reopen_") as tmp_dir:
            db_path = Path(tmp_dir) / "reopen.sqlite3"
            db1 = VaultDB(db_path)
            db1.seed_from_baseline_file(BASELINE_PATH)
            t1 = RagTribunalService.from_vault_and_policy(db1, POLICY_PATH)
            t1.invalidate_edition_and_propagate(
                edition_id="PAT-CN2024101542-REV1",
                expected_lock_version=1,
                reason="persisted_withdrawal",
            )
            db1.close()

            db2 = VaultDB(db_path)
            try:
                t2 = RagTribunalService.from_vault_and_policy(db2, POLICY_PATH)
                ed = t2.version_invalidator.get_edition("PAT-CN2024101542-REV1")
                assert ed is not None
                self.assertEqual(ed.status, "INVALIDATED")
                self.assertEqual(ed.lock_version, 2)
                _, ver_epoch = db2.get_epochs()
                self.assertEqual(ver_epoch, 2)
            finally:
                db2.close()


if __name__ == "__main__":
    unittest.main()
