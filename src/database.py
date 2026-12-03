"""Persistent SQLite database, authentication, RBAC, and audit logging.

Provides secure local persistence for:
- Users & roles (Administrator, Doctor, GeneticCounsellor, PatientReadOnly)
- Patients & linked couples (Case IDs, consent, demographics, pregnancy status)
- Dated laboratory reports (manual or CSV-parsed)
- VCF genetic analysis records (with SHA-256 integrity hash)
- ML inference runs (XGBoost & experimental HBB CNN)
- Clinical review, approval/rejection, and professional sign-off
- Report metadata and immutable audit logs
- Database backup and retention purging
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from .config import DATA_DIR

DEFAULT_DB_PATH = Path(os.environ.get("CLINICAL_DB_PATH", str(DATA_DIR / "clinical_cases.db")))


class UserRole(str, Enum):
    ADMINISTRATOR = "Administrator"
    DOCTOR = "Doctor"
    GENETIC_COUNSELLOR = "GeneticCounsellor"
    PATIENT_READ_ONLY = "PatientReadOnly"


class ReviewStatus(str, Enum):
    DRAFT = "Draft / Pending Review"
    REQUIRES_FURTHER_TESTING = "Requires Further Testing"
    SPECIALIST_REVIEW_REQUESTED = "Specialist Review Requested"
    APPROVED = "Approved"
    REJECTED = "Rejected"


_CLINICAL_ROLES = {UserRole.DOCTOR.value, UserRole.GENETIC_COUNSELLOR.value}
_EDIT_ROLES = {UserRole.ADMINISTRATOR.value, UserRole.DOCTOR.value, UserRole.GENETIC_COUNSELLOR.value}


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def hash_password(password: str, salt: bytes | None = None) -> str:
    """Hash a password with PBKDF2-HMAC-SHA256 (200,000 iterations)."""
    if len(password) < 6:
        raise ValueError("Password must be at least 6 characters.")
    salt_bytes = salt if salt is not None else os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_bytes, 200_000)
    return f"pbkdf2_sha256$200000${salt_bytes.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2 hash."""
    try:
        scheme, iters_s, salt_hex, digest_hex = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, int(iters_s))
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError):
        return False


class PermissionErrorRole(PermissionError):
    """Raised when a user lacks permission for a clinical or admin action."""


class ClinicalDatabase:
    """SQLite-backed clinical case repository with RBAC and audit logging."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    assigned_case_id TEXT,
                    active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS patients (
                    patient_id TEXT PRIMARY KEY,
                    full_name TEXT NOT NULL,
                    age INTEGER,
                    biological_role TEXT NOT NULL,
                    family_history_status TEXT NOT NULL DEFAULT 'Unknown',
                    family_history_notes TEXT NOT NULL DEFAULT '',
                    medical_history TEXT NOT NULL DEFAULT '',
                    consent_recorded INTEGER NOT NULL DEFAULT 0,
                    consent_date TEXT NOT NULL DEFAULT '',
                    created_by TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS cases (
                    case_id TEXT PRIMARY KEY,
                    mother_patient_id TEXT NOT NULL REFERENCES patients(patient_id),
                    father_patient_id TEXT NOT NULL REFERENCES patients(patient_id),
                    pathway TEXT NOT NULL,
                    gestational_age_weeks REAL,
                    previous_pregnancies INTEGER NOT NULL DEFAULT 0,
                    previous_affected_children INTEGER NOT NULL DEFAULT 0,
                    review_status TEXT NOT NULL DEFAULT 'Draft / Pending Review',
                    reviewer_username TEXT NOT NULL DEFAULT '',
                    reviewer_role TEXT NOT NULL DEFAULT '',
                    review_date TEXT NOT NULL DEFAULT '',
                    clinical_notes TEXT NOT NULL DEFAULT '',
                    counselling_notes TEXT NOT NULL DEFAULT '',
                    further_testing_notes TEXT NOT NULL DEFAULT '',
                    signed_off INTEGER NOT NULL DEFAULT 0,
                    signed_off_at TEXT NOT NULL DEFAULT '',
                    created_by TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS lab_records (
                    record_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_id TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
                    patient_id TEXT NOT NULL REFERENCES patients(patient_id) ON DELETE CASCADE,
                    test_date TEXT NOT NULL DEFAULT '',
                    lab_source TEXT NOT NULL DEFAULT '',
                    entry_mode TEXT NOT NULL DEFAULT 'manual',
                    payload_json TEXT NOT NULL,
                    interpretation_json TEXT NOT NULL,
                    created_by TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS vcf_records (
                    record_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_id TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
                    patient_id TEXT NOT NULL REFERENCES patients(patient_id) ON DELETE CASCADE,
                    filename TEXT NOT NULL,
                    sha256_hash TEXT NOT NULL,
                    genome_build TEXT NOT NULL DEFAULT 'GRCh38',
                    qc_summary_json TEXT NOT NULL,
                    interpretation_json TEXT NOT NULL,
                    usable_dosages_json TEXT NOT NULL,
                    created_by TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS ml_runs (
                    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_id TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
                    patient_id TEXT NOT NULL,
                    model_type TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    input_summary_json TEXT NOT NULL,
                    output_json TEXT NOT NULL,
                    created_by TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS report_metadata (
                    report_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_id TEXT NOT NULL REFERENCES cases(case_id) ON DELETE CASCADE,
                    generated_by TEXT NOT NULL,
                    generated_at TEXT NOT NULL,
                    review_status_at_export TEXT NOT NULL,
                    sha256_pdf TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_logs (
                    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    username TEXT NOT NULL,
                    role TEXT NOT NULL,
                    action TEXT NOT NULL,
                    target_type TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    details_json TEXT NOT NULL
                );
                """
            )

    def _log(
        self,
        conn: sqlite3.Connection,
        username: str,
        role: str,
        action: str,
        target_type: str,
        target_id: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        conn.execute(
            """
            INSERT INTO audit_logs (timestamp, username, role, action, target_type, target_id, details_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (_utc_now(), username, role, action, target_type, target_id, json.dumps(details or {})),
        )

    # ------------------------------------------------------------------ #
    # Users & Authentication
    # ------------------------------------------------------------------ #
    def ensure_default_users(self) -> None:
        """Seed initial evaluation accounts if the users table is empty."""
        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
            if count > 0:
                return
            defaults = [
                ("admin", "System Administrator", UserRole.ADMINISTRATOR.value, os.environ.get("CLINICAL_ADMIN_PASSWORD", "Admin@1234"), None),
                ("dr_sharma", "Dr. A. Sharma (Haematologist)", UserRole.DOCTOR.value, os.environ.get("CLINICAL_DOCTOR_PASSWORD", "Doctor@1234"), None),
                ("gc_patel", "M. Patel (Genetic Counsellor)", UserRole.GENETIC_COUNSELLOR.value, os.environ.get("CLINICAL_COUNSELLOR_PASSWORD", "Counsellor@1234"), None),
                ("patient_portal", "Patient Read-Only Account", UserRole.PATIENT_READ_ONLY.value, os.environ.get("CLINICAL_PATIENT_PASSWORD", "Patient@1234"), None),
            ]
            now = _utc_now()
            for uname, fname, role, pwd, cid in defaults:
                conn.execute(
                    """
                    INSERT INTO users (username, full_name, role, password_hash, assigned_case_id, active, created_at)
                    VALUES (?, ?, ?, ?, ?, 1, ?)
                    """,
                    (uname, fname, role, hash_password(pwd), cid, now),
                )
                self._log(conn, "system", "System", "SEED_USER", "user", uname, {"role": role})

    def create_user(
        self,
        actor_username: str,
        actor_role: str,
        username: str,
        full_name: str,
        role: UserRole,
        password: str,
        assigned_case_id: str | None = None,
    ) -> None:
        if actor_role != UserRole.ADMINISTRATOR.value:
            raise PermissionErrorRole("Only Administrators can create users.")
        if role == UserRole.PATIENT_READ_ONLY and not assigned_case_id:
            raise ValueError("PatientReadOnly accounts must specify assigned_case_id for data isolation.")
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO users (username, full_name, role, password_hash, assigned_case_id, active, created_at)
                VALUES (?, ?, ?, ?, ?, 1, ?)
                """,
                (username.strip(), full_name.strip(), role.value, hash_password(password), assigned_case_id, now),
            )
            self._log(conn, actor_username, actor_role, "CREATE_USER", "user", username, {"new_role": role.value})

    def authenticate(self, username: str, password: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT username, full_name, role, password_hash, assigned_case_id, active FROM users WHERE username = ?",
                (username.strip(),),
            ).fetchone()
            if row is None or not row["active"]:
                self._log(conn, username.strip() or "<blank>", "Anonymous", "LOGIN_FAILED", "user", username)
                return None
            if not verify_password(password, row["password_hash"]):
                self._log(conn, row["username"], row["role"], "LOGIN_FAILED", "user", row["username"])
                return None
            self._log(conn, row["username"], row["role"], "LOGIN_SUCCESS", "user", row["username"])
            return {
                "username": row["username"],
                "full_name": row["full_name"],
                "role": row["role"],
                "assigned_case_id": row["assigned_case_id"],
            }

    def list_users(self, actor_role: str) -> list[dict[str, Any]]:
        if actor_role != UserRole.ADMINISTRATOR.value:
            raise PermissionErrorRole("Only Administrators can list users.")
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT username, full_name, role, assigned_case_id, active, created_at FROM users ORDER BY username"
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------ #
    # Authorization helpers
    # ------------------------------------------------------------------ #
    def _require_edit(self, role: str) -> None:
        if role not in _EDIT_ROLES:
            raise PermissionErrorRole(f"Role '{role}' does not have permission to create or modify clinical records.")

    def _require_case_access(self, user: dict[str, Any], case_id: str) -> None:
        if user["role"] == UserRole.PATIENT_READ_ONLY.value:
            if user.get("assigned_case_id") != case_id:
                raise PermissionErrorRole("Access denied: PatientReadOnly users may only view their assigned case.")

    # ------------------------------------------------------------------ #
    # Patients & Cases
    # ------------------------------------------------------------------ #
    def upsert_patient(
        self,
        actor: dict[str, Any],
        *,
        patient_id: str,
        full_name: str,
        age: int | None,
        biological_role: str,
        family_history_status: str = "Unknown",
        family_history_notes: str = "",
        medical_history: str = "",
        consent_recorded: bool = False,
        consent_date: str = "",
    ) -> None:
        self._require_edit(actor["role"])
        if not patient_id.strip():
            raise ValueError("patient_id cannot be empty.")
        if not consent_recorded:
            raise ValueError("Patient data processing consent must be recorded before saving.")
        now = _utc_now()
        with self._connect() as conn:
            existing = conn.execute("SELECT patient_id FROM patients WHERE patient_id = ?", (patient_id,)).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO patients (
                        patient_id, full_name, age, biological_role, family_history_status,
                        family_history_notes, medical_history, consent_recorded, consent_date,
                        created_by, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        patient_id.strip(), full_name.strip(), age, biological_role,
                        family_history_status, family_history_notes.strip(), medical_history.strip(),
                        1 if consent_recorded else 0, consent_date or now[:10],
                        actor["username"], now, now,
                    ),
                )
                self._log(conn, actor["username"], actor["role"], "CREATE_PATIENT", "patient", patient_id)
            else:
                conn.execute(
                    """
                    UPDATE patients
                    SET full_name=?, age=?, biological_role=?, family_history_status=?,
                        family_history_notes=?, medical_history=?, consent_recorded=?, consent_date=?, updated_at=?
                    WHERE patient_id=?
                    """,
                    (
                        full_name.strip(), age, biological_role, family_history_status,
                        family_history_notes.strip(), medical_history.strip(),
                        1 if consent_recorded else 0, consent_date or now[:10], now, patient_id.strip(),
                    ),
                )
                self._log(conn, actor["username"], actor["role"], "UPDATE_PATIENT", "patient", patient_id)

    def create_or_update_case(
        self,
        actor: dict[str, Any],
        *,
        case_id: str,
        mother_patient_id: str,
        father_patient_id: str,
        pathway: str,
        gestational_age_weeks: float | None = None,
        previous_pregnancies: int = 0,
        previous_affected_children: int = 0,
    ) -> None:
        self._require_edit(actor["role"])
        if not case_id.strip():
            raise ValueError("case_id cannot be empty.")
        if pathway not in ("planning", "pregnant"):
            raise ValueError(f"pathway must be 'planning' or 'pregnant', got {pathway!r}")
        if mother_patient_id == father_patient_id:
            raise ValueError("Mother and Father patient IDs must be distinct.")
        now = _utc_now()
        with self._connect() as conn:
            existing = conn.execute("SELECT case_id FROM cases WHERE case_id = ?", (case_id,)).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO cases (
                        case_id, mother_patient_id, father_patient_id, pathway,
                        gestational_age_weeks, previous_pregnancies, previous_affected_children,
                        created_by, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        case_id.strip(), mother_patient_id, father_patient_id, pathway,
                        gestational_age_weeks if pathway == "pregnant" else None,
                        int(previous_pregnancies), int(previous_affected_children),
                        actor["username"], now, now,
                    ),
                )
                self._log(conn, actor["username"], actor["role"], "CREATE_CASE", "case", case_id, {"pathway": pathway})
            else:
                conn.execute(
                    """
                    UPDATE cases
                    SET mother_patient_id=?, father_patient_id=?, pathway=?,
                        gestational_age_weeks=?, previous_pregnancies=?, previous_affected_children=?, updated_at=?
                    WHERE case_id=?
                    """,
                    (
                        mother_patient_id, father_patient_id, pathway,
                        gestational_age_weeks if pathway == "pregnant" else None,
                        int(previous_pregnancies), int(previous_affected_children), now, case_id.strip(),
                    ),
                )
                self._log(conn, actor["username"], actor["role"], "UPDATE_CASE", "case", case_id, {"pathway": pathway})

    def list_cases(self, actor: dict[str, Any]) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if actor["role"] == UserRole.PATIENT_READ_ONLY.value:
                cid = actor.get("assigned_case_id")
                if not cid:
                    return []
                rows = conn.execute("SELECT * FROM cases WHERE case_id = ?", (cid,)).fetchall()
            else:
                rows = conn.execute("SELECT * FROM cases ORDER BY updated_at DESC").fetchall()
            return [dict(r) for r in rows]

    def get_case_bundle(self, actor: dict[str, Any], case_id: str) -> dict[str, Any]:
        self._require_case_access(actor, case_id)
        with self._connect() as conn:
            case = conn.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
            if case is None:
                raise KeyError(f"Case '{case_id}' not found.")
            mother = conn.execute("SELECT * FROM patients WHERE patient_id = ?", (case["mother_patient_id"],)).fetchone()
            father = conn.execute("SELECT * FROM patients WHERE patient_id = ?", (case["father_patient_id"],)).fetchone()
            labs = conn.execute(
                "SELECT * FROM lab_records WHERE case_id = ? ORDER BY created_at DESC", (case_id,)
            ).fetchall()
            vcfs = conn.execute(
                "SELECT * FROM vcf_records WHERE case_id = ? ORDER BY created_at DESC", (case_id,)
            ).fetchall()
            ml_runs = conn.execute(
                "SELECT * FROM ml_runs WHERE case_id = ? ORDER BY created_at DESC", (case_id,)
            ).fetchall()
            reports = conn.execute(
                "SELECT * FROM report_metadata WHERE case_id = ? ORDER BY generated_at DESC", (case_id,)
            ).fetchall()
            return {
                "case": dict(case),
                "mother": dict(mother) if mother else None,
                "father": dict(father) if father else None,
                "lab_records": [dict(r) for r in labs],
                "vcf_records": [dict(r) for r in vcfs],
                "ml_runs": [dict(r) for r in ml_runs],
                "reports": [dict(r) for r in reports],
            }

    # ------------------------------------------------------------------ #
    # Lab, VCF, ML, Review, Report metadata
    # ------------------------------------------------------------------ #
    def save_lab_record(
        self,
        actor: dict[str, Any],
        *,
        case_id: str,
        patient_id: str,
        test_date: str,
        lab_source: str,
        entry_mode: str,
        payload: dict[str, Any],
        interpretation: dict[str, Any],
    ) -> int:
        self._require_edit(actor["role"])
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO lab_records (
                    case_id, patient_id, test_date, lab_source, entry_mode,
                    payload_json, interpretation_json, created_by, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case_id, patient_id, test_date, lab_source, entry_mode,
                    json.dumps(payload), json.dumps(interpretation), actor["username"], now,
                ),
            )
            rec_id = int(cur.lastrowid)
            self._log(conn, actor["username"], actor["role"], "SAVE_LAB_RECORD", "lab_record", str(rec_id), {"case_id": case_id, "patient_id": patient_id})
            return rec_id

    def save_vcf_record(
        self,
        actor: dict[str, Any],
        *,
        case_id: str,
        patient_id: str,
        filename: str,
        raw_bytes: bytes,
        genome_build: str,
        qc_summary: dict[str, Any],
        interpretation: dict[str, Any],
        usable_dosages: dict[str, int | None],
    ) -> int:
        self._require_edit(actor["role"])
        sha = hashlib.sha256(raw_bytes).hexdigest()
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO vcf_records (
                    case_id, patient_id, filename, sha256_hash, genome_build,
                    qc_summary_json, interpretation_json, usable_dosages_json, created_by, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case_id, patient_id, filename, sha, genome_build,
                    json.dumps(qc_summary), json.dumps(interpretation), json.dumps(usable_dosages),
                    actor["username"], now,
                ),
            )
            rec_id = int(cur.lastrowid)
            self._log(conn, actor["username"], actor["role"], "SAVE_VCF_RECORD", "vcf_record", str(rec_id), {"case_id": case_id, "patient_id": patient_id, "sha256": sha})
            return rec_id

    def save_ml_run(
        self,
        actor: dict[str, Any],
        *,
        case_id: str,
        patient_id: str,
        model_type: str,
        model_version: str,
        input_summary: dict[str, Any],
        output: dict[str, Any],
    ) -> int:
        self._require_edit(actor["role"])
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO ml_runs (
                    case_id, patient_id, model_type, model_version,
                    input_summary_json, output_json, created_by, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case_id, patient_id, model_type, model_version,
                    json.dumps(input_summary, default=str), json.dumps(output, default=str),
                    actor["username"], now,
                ),
            )
            run_id = int(cur.lastrowid)
            self._log(conn, actor["username"], actor["role"], "RUN_ML_INFERENCE", "ml_run", str(run_id), {"case_id": case_id, "model_type": model_type})
            return run_id

    def review_and_sign_off_case(
        self,
        actor: dict[str, Any],
        *,
        case_id: str,
        review_status: ReviewStatus,
        clinical_notes: str,
        counselling_notes: str,
        further_testing_notes: str,
        sign_off: bool = False,
    ) -> None:
        if actor["role"] not in _CLINICAL_ROLES:
            raise PermissionErrorRole("Only a Doctor or GeneticCounsellor may review, approve, or sign off clinical assessments.")
        now = _utc_now()
        if sign_off and review_status != ReviewStatus.APPROVED:
            raise ValueError("A case must be Approved before professional sign-off.")
        with self._connect() as conn:
            existing = conn.execute("SELECT case_id FROM cases WHERE case_id = ?", (case_id,)).fetchone()
            if existing is None:
                raise KeyError(f"Case '{case_id}' not found.")
            conn.execute(
                """
                UPDATE cases
                SET review_status=?, reviewer_username=?, reviewer_role=?, review_date=?,
                    clinical_notes=?, counselling_notes=?, further_testing_notes=?,
                    signed_off=?, signed_off_at=?, updated_at=?
                WHERE case_id=?
                """,
                (
                    review_status.value, actor["username"], actor["role"], now,
                    clinical_notes.strip(), counselling_notes.strip(), further_testing_notes.strip(),
                    1 if sign_off else 0, now if sign_off else "", now, case_id,
                ),
            )
            self._log(
                conn, actor["username"], actor["role"],
                "SIGN_OFF_CASE" if sign_off else "REVIEW_CASE",
                "case", case_id, {"review_status": review_status.value, "signed_off": sign_off},
            )

    def record_report_export(self, actor: dict[str, Any], *, case_id: str, review_status: str, pdf_bytes: bytes) -> int:
        self._require_case_access(actor, case_id)
        sha = hashlib.sha256(pdf_bytes).hexdigest()
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO report_metadata (case_id, generated_by, generated_at, review_status_at_export, sha256_pdf)
                VALUES (?, ?, ?, ?, ?)
                """,
                (case_id, actor["username"], now, review_status, sha),
            )
            rep_id = int(cur.lastrowid)
            self._log(conn, actor["username"], actor["role"], "EXPORT_PDF_REPORT", "report", str(rep_id), {"case_id": case_id, "sha256_pdf": sha})
            return rep_id

    def get_audit_logs(self, actor_role: str, limit: int = 200) -> list[dict[str, Any]]:
        if actor_role not in {UserRole.ADMINISTRATOR.value, UserRole.DOCTOR.value, UserRole.GENETIC_COUNSELLOR.value}:
            raise PermissionErrorRole("Audit logs are restricted to clinical and administrative staff.")
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_logs ORDER BY log_id DESC LIMIT ?", (int(limit),)
            ).fetchall()
            return [dict(r) for r in rows]

    def backup_database(self, actor: dict[str, Any], dest_path: Path | str) -> Path:
        if actor["role"] != UserRole.ADMINISTRATOR.value:
            raise PermissionErrorRole("Only Administrators can run database backups.")
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as src, sqlite3.connect(dest) as dst:
            src.backup(dst)
        with self._connect() as conn:
            self._log(conn, actor["username"], actor["role"], "BACKUP_DATABASE", "database", str(dest))
        return dest

    def purge_old_cases(self, actor: dict[str, Any], retention_days: int) -> int:
        if actor["role"] != UserRole.ADMINISTRATOR.value:
            raise PermissionErrorRole("Only Administrators can purge retained records.")
        if retention_days < 1:
            raise ValueError("retention_days must be >= 1.")
        cutoff = (datetime.now(timezone.utc) - timedelta(days=retention_days)).replace(microsecond=0).isoformat()
        with self._connect() as conn:
            old = conn.execute("SELECT case_id FROM cases WHERE updated_at < ?", (cutoff,)).fetchall()
            case_ids = [r["case_id"] for r in old]
            for cid in case_ids:
                conn.execute("DELETE FROM cases WHERE case_id = ?", (cid,))
            self._log(
                conn, actor["username"], actor["role"], "PURGE_RETENTION",
                "database", f"older_than_{retention_days}d", {"deleted_cases": case_ids},
            )
            return len(case_ids)
