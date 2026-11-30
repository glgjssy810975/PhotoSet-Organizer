from __future__ import annotations

import hashlib
import base64
import urllib.request
import urllib.error
import urllib.parse
import json
import os
import sqlite3
import struct
import threading
import time
import shutil
import uuid
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta
from collections import defaultdict
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field
from PIL import Image, ExifTags, ImageOps

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WORKSPACE = ROOT / "workspace"
SUPPORTED = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
DB_LOCK = threading.RLock()
SCAN_LOCK = threading.RLock()
HASH_LOCK = threading.RLock()
SIMILARITY_LOCK = threading.RLock()
VISUAL_LOCK = threading.RLock()
METADATA_LOCK = threading.RLock()
OUTFIT_LOCK = threading.RLock()
_WORKSPACE_OVERRIDE: Optional[Path] = None

SCAN_STATE = {
    "running": False, "stop": False, "scanned": 0, "added": 0,
    "errors": 0, "current": "", "started": None, "finished": None,
    "source": "", "message": "尚未开始扫描"
}
HASH_STATE = {
    "running": False, "stop": False, "processed": 0, "total": 0,
    "bytes_processed": 0, "bytes_total": 0, "errors": 0,
    "current": "", "started": None, "finished": None,
    "message": "尚未计算图片指纹"
}
SIMILARITY_STATE = {
    "running": False, "stop": False, "processed": 0, "total": 0,
    "pairs": 0, "skipped_buckets": 0, "truncated": False,
    "threshold": 6, "started": None, "finished": None,
    "message": "尚未分析近似图片"
}
VISUAL_MODEL = "dinov2_vits14"
VISUAL_STATE = {
    "running": False, "stop": False, "stage": "idle", "processed": 0, "total": 0,
    "errors": 0, "pairs": 0, "current": "", "device": "未检测",
    "model": VISUAL_MODEL, "started": None, "finished": None,
    "message": "尚未计算视觉特征"
}
METADATA_STATE = {
    "running": False, "stop": False, "processed": 0, "total": 0, "cached": 0,
    "errors": 0, "current": "", "started": None, "finished": None,
    "message": "尚未分析图片附属信息"
}
OUTFIT_STATE = {
    "running": False, "stop": False, "processed": 0, "total": 0, "success": 0,
    "errors": 0, "current": "", "model": "", "num_ctx": 8192, "batch_size": 3,
    "started": None, "finished": None,
    "message": "尚未进行服装分析"
}

app = FastAPI(title="PhotoSet Organizer V0.4.4")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8765", "http://localhost:8765"],
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["*"],
)


class ScanRequest(BaseModel):
    source: str
    workspace: Optional[str] = None


class WorkspaceSelectRequest(BaseModel):
    workspace: str = Field(min_length=1)


class SimilarityRequest(BaseModel):
    threshold: int = Field(default=6, ge=1, le=10)


class GroupCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    image_ids: list[int] = Field(min_length=1, max_length=300)


class GroupMembersRequest(BaseModel):
    image_ids: list[int] = Field(min_length=1, max_length=300)


class VisualPairReviewItem(BaseModel):
    image_a: int
    image_b: int
    exclude: bool = True


class VisualPairReviewRequest(BaseModel):
    items: list[VisualPairReviewItem] = Field(min_length=1, max_length=2000)


class NearPairReviewItem(BaseModel):
    image_a: int
    image_b: int
    exclude: bool = True


class NearPairReviewRequest(BaseModel):
    items: list[NearPairReviewItem] = Field(min_length=1, max_length=2000)


class CleanupKeepRequest(BaseModel):
    cluster_id: int
    keep_image_id: int


class CleanupMoveRequest(BaseModel):
    quarantine_dir: str = Field(min_length=1, max_length=1000)


class MetadataBuildRequest(BaseModel):
    # Lower and upper bounds for the time difference between adjacent photos.
    # The lower bound may be 0; the upper bound may be as large as 48 hours.
    min_gap_minutes: int = Field(default=0, ge=0, le=720)
    max_gap_minutes: int = Field(default=1440, ge=1, le=2880)


class CandidateSplitRequest(BaseModel):
    image_ids: list[int] = Field(min_length=1, max_length=300)
    name: Optional[str] = Field(default=None, max_length=120)


class CandidateConfirmRequest(BaseModel):
    name: Optional[str] = Field(default=None, max_length=120)


class CandidateMergeRequest(BaseModel):
    candidate_ids: list[int] = Field(min_length=2, max_length=20)
    target_id: Optional[int] = None
    name: Optional[str] = Field(default=None, max_length=120)


class OutfitOllamaConfigRequest(BaseModel):
    base_url: str = Field(default="http://127.0.0.1:11434", min_length=8, max_length=300)
    model: str = Field(default="qwen3-vl:4b", max_length=120)
    num_ctx: int = Field(default=8192, ge=4096, le=12288)
    batch_size: int = Field(default=3, ge=1, le=3)


class OutfitAnalysisRequest(BaseModel):
    group_ids: list[int] = Field(min_length=1, max_length=20)


class OutfitGroupMergeRequest(BaseModel):
    group_ids: list[int] = Field(min_length=2, max_length=20)
    target_id: Optional[int] = None
    name: Optional[str] = Field(default=None, max_length=120)


class OutfitClassificationRequest(BaseModel):
    outfit_type_id: Optional[int] = None
    outfit_style_id: Optional[int] = None
    consistency: str = Field(default="unknown", max_length=32)
    main_colors: list[str] = Field(default_factory=list, max_length=12)
    notes: str = Field(default="", max_length=2000)


class OutfitTypeCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=80)


class OutfitStyleCreateRequest(BaseModel):
    type_id: int
    name: str = Field(min_length=1, max_length=80)


class PhotoGroupSplitRequest(BaseModel):
    image_ids: list[int] = Field(min_length=1, max_length=3000)
    name: str = Field(min_length=1, max_length=120)



def set_workspace(path: Path) -> None:
    global _WORKSPACE_OVERRIDE
    _WORKSPACE_OVERRIDE = path.expanduser().resolve()
    _WORKSPACE_OVERRIDE.mkdir(parents=True, exist_ok=True)
    (_WORKSPACE_OVERRIDE / "thumbnails").mkdir(parents=True, exist_ok=True)


def current_workspace() -> Path:
    if _WORKSPACE_OVERRIDE is not None:
        p = _WORKSPACE_OVERRIDE
    else:
        p = Path(os.environ.get("PHOTOSET_WORKSPACE", str(DEFAULT_WORKSPACE))).expanduser().resolve()
    p.mkdir(parents=True, exist_ok=True)
    (p / "thumbnails").mkdir(parents=True, exist_ok=True)
    return p


_DB_INIT_LOCK = threading.Lock()
_INITIALIZED_DATABASES: set[str] = set()


def _initialize_database(db_path: Path) -> None:
    """Create/migrate the schema once per database. Existing V0.1 data is preserved."""
    key = str(db_path.resolve()).casefold()
    with _DB_INIT_LOCK:
        if key in _INITIALIZED_DATABASES:
            return

        db_path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + 30
        while True:
            con = sqlite3.connect(db_path, timeout=30, check_same_thread=False)
            try:
                con.execute("PRAGMA busy_timeout=30000")
                con.execute("PRAGMA journal_mode=WAL")
                con.execute("""
                CREATE TABLE IF NOT EXISTS images (
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  path TEXT NOT NULL UNIQUE,
                  name TEXT NOT NULL,
                  ext TEXT NOT NULL,
                  size INTEGER NOT NULL,
                  mtime REAL NOT NULL,
                  width INTEGER,
                  height INTEGER,
                  exif_json TEXT,
                  status TEXT NOT NULL DEFAULT 'ok',
                  scanned_at REAL NOT NULL
                )""")
                existing = {row[1] for row in con.execute("PRAGMA table_info(images)").fetchall()}
                migrations = {
                    "sha256": "TEXT",
                    "dhash": "TEXT",
                    "hash_status": "TEXT",
                    "hash_size": "INTEGER",
                    "hash_mtime": "REAL",
                    "hashed_at": "REAL",
                }
                for column, sql_type in migrations.items():
                    if column not in existing:
                        con.execute(f"ALTER TABLE images ADD COLUMN {column} {sql_type}")
                con.execute("CREATE INDEX IF NOT EXISTS idx_images_name ON images(name)")
                con.execute("CREATE INDEX IF NOT EXISTS idx_images_sha256 ON images(sha256)")
                con.execute("CREATE INDEX IF NOT EXISTS idx_images_dhash ON images(dhash)")
                con.execute("""
                CREATE TABLE IF NOT EXISTS near_pairs (
                    image_a INTEGER NOT NULL,
                    image_b INTEGER NOT NULL,
                    distance INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY(image_a, image_b),
                    FOREIGN KEY(image_a) REFERENCES images(id),
                    FOREIGN KEY(image_b) REFERENCES images(id)
                )""")
                con.execute("""
                CREATE TABLE IF NOT EXISTS near_pair_exclusions (
                    image_a INTEGER NOT NULL,
                    image_b INTEGER NOT NULL,
                    excluded_at REAL NOT NULL,
                    PRIMARY KEY(image_a, image_b),
                    FOREIGN KEY(image_a) REFERENCES images(id) ON DELETE CASCADE,
                    FOREIGN KEY(image_b) REFERENCES images(id) ON DELETE CASCADE
                )""")
                con.execute("""
                CREATE TABLE IF NOT EXISTS app_state (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )""")
                # Existing V0.2/V0.3 databases may already contain dHash pairs.
                # Treat them as analyzed, but require a fresh human review before visual retrieval.
                existing_near_count = con.execute("SELECT COUNT(*) FROM near_pairs").fetchone()[0]
                con.execute("INSERT OR IGNORE INTO app_state(key,value,updated_at) VALUES('near_similarity_ready',?,?)",
                            ("1" if existing_near_count > 0 else "0", time.time()))
                con.execute("INSERT OR IGNORE INTO app_state(key,value,updated_at) VALUES('near_review_completed','0',?)",
                            (time.time(),))
                con.execute("INSERT OR IGNORE INTO app_state(key,value,updated_at) VALUES('near_similarity_truncated','0',?)",
                            (time.time(),))
                con.execute("""
                CREATE TABLE IF NOT EXISTS photo_groups (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )""")
                con.execute("""
                CREATE TABLE IF NOT EXISTS photo_group_members (
                    group_id INTEGER NOT NULL,
                    image_id INTEGER NOT NULL,
                    added_at REAL NOT NULL,
                    PRIMARY KEY(group_id, image_id),
                    FOREIGN KEY(group_id) REFERENCES photo_groups(id) ON DELETE CASCADE,
                    FOREIGN KEY(image_id) REFERENCES images(id) ON DELETE CASCADE
                )""")
                con.execute("CREATE INDEX IF NOT EXISTS idx_group_members_image ON photo_group_members(image_id)")
                con.execute("""
                CREATE TABLE IF NOT EXISTS outfit_types (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL UNIQUE,
                    sort_order INTEGER NOT NULL DEFAULT 100,
                    is_builtin INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                )""")
                con.execute("""
                CREATE TABLE IF NOT EXISTS outfit_styles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    type_id INTEGER NOT NULL,
                    name TEXT NOT NULL,
                    sort_order INTEGER NOT NULL DEFAULT 100,
                    is_builtin INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    UNIQUE(type_id,name),
                    FOREIGN KEY(type_id) REFERENCES outfit_types(id) ON DELETE CASCADE
                )""")
                con.execute("""
                CREATE TABLE IF NOT EXISTS photo_group_outfit (
                    group_id INTEGER PRIMARY KEY,
                    outfit_type_id INTEGER,
                    outfit_style_id INTEGER,
                    consistency TEXT NOT NULL DEFAULT 'unknown',
                    main_colors_json TEXT NOT NULL DEFAULT '[]',
                    notes TEXT NOT NULL DEFAULT '',
                    review_status TEXT NOT NULL DEFAULT 'pending',
                    source TEXT NOT NULL DEFAULT 'manual',
                    confidence REAL,
                    ai_suggestion_json TEXT NOT NULL DEFAULT '{}',
                    ai_sample_ids_json TEXT NOT NULL DEFAULT '[]',
                    ai_model TEXT NOT NULL DEFAULT '',
                    ai_status TEXT NOT NULL DEFAULT 'none',
                    ai_error TEXT NOT NULL DEFAULT '',
                    last_ai_at REAL,
                    updated_at REAL NOT NULL,
                    reviewed_at REAL,
                    FOREIGN KEY(group_id) REFERENCES photo_groups(id) ON DELETE CASCADE,
                    FOREIGN KEY(outfit_type_id) REFERENCES outfit_types(id),
                    FOREIGN KEY(outfit_style_id) REFERENCES outfit_styles(id)
                )""")
                con.execute("CREATE INDEX IF NOT EXISTS idx_photo_group_outfit_review ON photo_group_outfit(review_status,consistency)")
                con.execute("""
                CREATE TABLE IF NOT EXISTS photo_group_split_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    parent_group_id INTEGER NOT NULL,
                    new_group_id INTEGER NOT NULL,
                    image_ids_json TEXT NOT NULL,
                    old_classification_json TEXT NOT NULL DEFAULT '{}',
                    parent_updated_at_after REAL NOT NULL,
                    new_updated_at_after REAL NOT NULL,
                    created_at REAL NOT NULL,
                    undone_at REAL
                )""")
                con.execute("CREATE INDEX IF NOT EXISTS idx_photo_group_split_history ON photo_group_split_history(created_at DESC)")
                # Keep merged confirmed groups as reversible source records instead of deleting them.
                con.execute("""
                CREATE TABLE IF NOT EXISTS photo_group_merge_map (
                    source_group_id INTEGER PRIMARY KEY,
                    target_group_id INTEGER NOT NULL,
                    merged_at REAL NOT NULL,
                    FOREIGN KEY(source_group_id) REFERENCES photo_groups(id),
                    FOREIGN KEY(target_group_id) REFERENCES photo_groups(id)
                )""")
                con.execute("CREATE INDEX IF NOT EXISTS idx_photo_group_merge_target ON photo_group_merge_map(target_group_id)")
                con.execute("""
                CREATE TABLE IF NOT EXISTS photo_group_merge_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    undone_at REAL
                )""")
                con.execute("CREATE INDEX IF NOT EXISTS idx_photo_group_merge_history_created ON photo_group_merge_history(created_at DESC)")

                # Seed a conservative starter taxonomy. Users can add types/styles from the UI.
                default_taxonomy = [
                    ("制服", ["水手服", "西式制服", "职业制服", "其他/未细分"]),
                    ("女仆装", ["经典女仆装", "洛丽塔风格女仆装", "其他/未细分"]),
                    ("和服/浴衣", ["振袖", "浴衣", "访问着", "其他/未细分"]),
                    ("旗袍", ["传统旗袍", "改良旗袍", "其他/未细分"]),
                    ("洛丽塔", ["Sweet", "Classic", "Gothic", "其他/未细分"]),
                    ("礼服", ["晚礼服", "婚纱", "舞台礼服", "其他/未细分"]),
                    ("泳装", ["连体泳装", "分体泳装", "其他/未细分"]),
                    ("运动装", ["运动套装", "体操服", "其他/未细分"]),
                    ("日常服装", ["连衣裙", "上衣/衬衫", "裤装", "其他/未细分"]),
                    ("角色扮演服装", ["动漫/游戏角色服装", "影视角色服装", "原创角色服装", "其他/未细分"]),
                    ("舞台演出服", ["舞台表演服", "偶像演出服", "其他/未细分"]),
                    ("其他", ["其他/未细分"]),
                    ("待确认", ["未判断"]),
                ]
                for type_order, (type_name, style_names) in enumerate(default_taxonomy, start=1):
                    con.execute("INSERT OR IGNORE INTO outfit_types(name,sort_order,is_builtin,created_at) VALUES(?,?,1,?)",
                                (type_name, type_order, time.time()))
                    type_row = con.execute("SELECT id FROM outfit_types WHERE name=?", (type_name,)).fetchone()
                    for style_order, style_name in enumerate(style_names, start=1):
                        con.execute("INSERT OR IGNORE INTO outfit_styles(type_id,name,sort_order,is_builtin,created_at) VALUES(?,?,?,1,?)",
                                    (type_row[0], style_name, style_order, time.time()))
                con.execute("""
                CREATE TABLE IF NOT EXISTS visual_features (
                    image_id INTEGER PRIMARY KEY,
                    model TEXT NOT NULL,
                    vector BLOB,
                    feature_dim INTEGER NOT NULL DEFAULT 0,
                    file_size INTEGER,
                    file_mtime REAL,
                    status TEXT NOT NULL DEFAULT 'ok',
                    created_at REAL NOT NULL,
                    FOREIGN KEY(image_id) REFERENCES images(id) ON DELETE CASCADE
                )""")
                con.execute("""
                CREATE TABLE IF NOT EXISTS visual_pairs (
                    image_a INTEGER NOT NULL,
                    image_b INTEGER NOT NULL,
                    similarity REAL NOT NULL,
                    model TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY(image_a, image_b),
                    FOREIGN KEY(image_a) REFERENCES images(id) ON DELETE CASCADE,
                    FOREIGN KEY(image_b) REFERENCES images(id) ON DELETE CASCADE
                )""")
                con.execute("""
                CREATE TABLE IF NOT EXISTS visual_pair_exclusions (
                    image_a INTEGER NOT NULL,
                    image_b INTEGER NOT NULL,
                    model TEXT NOT NULL,
                    excluded_at REAL NOT NULL,
                    PRIMARY KEY(image_a, image_b, model),
                    FOREIGN KEY(image_a) REFERENCES images(id) ON DELETE CASCADE,
                    FOREIGN KEY(image_b) REFERENCES images(id) ON DELETE CASCADE
                )""")
                visual_pair_columns = {row[1] for row in con.execute("PRAGMA table_info(visual_pairs)").fetchall()}
                if "metadata_scope" not in visual_pair_columns:
                    con.execute("ALTER TABLE visual_pairs ADD COLUMN metadata_scope TEXT NOT NULL DEFAULT 'global'")
                if "metadata_reason" not in visual_pair_columns:
                    con.execute("ALTER TABLE visual_pairs ADD COLUMN metadata_reason TEXT NOT NULL DEFAULT ''")
                con.execute("CREATE INDEX IF NOT EXISTS idx_visual_pairs_similarity ON visual_pairs(similarity)")
                con.execute("CREATE INDEX IF NOT EXISTS idx_visual_pairs_scope ON visual_pairs(metadata_scope)")
                con.execute("CREATE INDEX IF NOT EXISTS idx_visual_pair_exclusions_model ON visual_pair_exclusions(model)")
                con.execute("CREATE INDEX IF NOT EXISTS idx_visual_features_model ON visual_features(model)")
                con.execute("""
                CREATE TABLE IF NOT EXISTS photo_metadata (
                    image_id INTEGER PRIMARY KEY,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    capture_time TEXT,
                    capture_epoch REAL,
                    capture_source TEXT NOT NULL DEFAULT '',
                    camera_make TEXT NOT NULL DEFAULT '',
                    camera_model TEXT NOT NULL DEFAULT '',
                    lens_model TEXT NOT NULL DEFAULT '',
                    software TEXT NOT NULL DEFAULT '',
                    creator TEXT NOT NULL DEFAULT '',
                    copyright TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL DEFAULT '',
                    caption TEXT NOT NULL DEFAULT '',
                    keywords_json TEXT NOT NULL DEFAULT '[]',
                    source_folder TEXT NOT NULL DEFAULT '',
                    has_exif INTEGER NOT NULL DEFAULT 0,
                    has_xmp INTEGER NOT NULL DEFAULT 0,
                    has_iptc INTEGER NOT NULL DEFAULT 0,
                    file_size INTEGER,
                    file_mtime REAL,
                    status TEXT NOT NULL DEFAULT 'ok',
                    error TEXT NOT NULL DEFAULT '',
                    analyzed_at REAL NOT NULL,
                    FOREIGN KEY(image_id) REFERENCES images(id) ON DELETE CASCADE
                )""")
                con.execute("CREATE INDEX IF NOT EXISTS idx_photo_metadata_capture ON photo_metadata(capture_epoch)")
                con.execute("CREATE INDEX IF NOT EXISTS idx_photo_metadata_camera ON photo_metadata(camera_model)")
                con.execute("""
                CREATE TABLE IF NOT EXISTS metadata_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_key TEXT NOT NULL UNIQUE,
                    kind TEXT NOT NULL,
                    label TEXT NOT NULL,
                    start_time TEXT NOT NULL DEFAULT '',
                    end_time TEXT NOT NULL DEFAULT '',
                    member_count INTEGER NOT NULL DEFAULT 0,
                    confidence TEXT NOT NULL DEFAULT '弱',
                    score REAL NOT NULL DEFAULT 0,
                    reasons_json TEXT NOT NULL DEFAULT '[]',
                    created_at REAL NOT NULL
                )""")
                con.execute("""
                CREATE TABLE IF NOT EXISTS metadata_session_members (
                    session_id INTEGER NOT NULL,
                    image_id INTEGER NOT NULL,
                    PRIMARY KEY(session_id,image_id),
                    FOREIGN KEY(session_id) REFERENCES metadata_sessions(id) ON DELETE CASCADE,
                    FOREIGN KEY(image_id) REFERENCES images(id) ON DELETE CASCADE
                )""")
                con.execute("CREATE INDEX IF NOT EXISTS idx_metadata_members_image ON metadata_session_members(image_id)")
                con.execute("""
                CREATE TABLE IF NOT EXISTS photo_set_candidates (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    parent_id INTEGER,
                    source_session_id INTEGER,
                    source_session_key TEXT NOT NULL DEFAULT '',
                    source_kind TEXT NOT NULL DEFAULT 'manual_split',
                    source_label TEXT NOT NULL DEFAULT '',
                    source_reasons_json TEXT NOT NULL DEFAULT '[]',
                    source_start_time TEXT NOT NULL DEFAULT '',
                    source_end_time TEXT NOT NULL DEFAULT '',
                    name TEXT NOT NULL,
                    confidence TEXT NOT NULL DEFAULT '需人工确认',
                    score REAL NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'pending',
                    member_count INTEGER NOT NULL DEFAULT 0,
                    confirmed_group_id INTEGER,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    FOREIGN KEY(parent_id) REFERENCES photo_set_candidates(id),
                    FOREIGN KEY(confirmed_group_id) REFERENCES photo_groups(id)
                )""")
                con.execute("""
                CREATE TABLE IF NOT EXISTS photo_set_candidate_members (
                    candidate_id INTEGER NOT NULL,
                    image_id INTEGER NOT NULL,
                    added_at REAL NOT NULL,
                    PRIMARY KEY(candidate_id,image_id),
                    FOREIGN KEY(candidate_id) REFERENCES photo_set_candidates(id) ON DELETE CASCADE,
                    FOREIGN KEY(image_id) REFERENCES images(id) ON DELETE CASCADE
                )""")
                candidate_columns = {row[1] for row in con.execute("PRAGMA table_info(photo_set_candidates)").fetchall()}
                candidate_migrations = {
                    "source_session_key": "TEXT NOT NULL DEFAULT ''",
                    "source_reasons_json": "TEXT NOT NULL DEFAULT '[]'",
                    "source_start_time": "TEXT NOT NULL DEFAULT ''",
                    "source_end_time": "TEXT NOT NULL DEFAULT ''",
                }
                for column, sql_type in candidate_migrations.items():
                    if column not in candidate_columns:
                        con.execute(f"ALTER TABLE photo_set_candidates ADD COLUMN {column} {sql_type}")
                con.execute("CREATE INDEX IF NOT EXISTS idx_set_candidates_status ON photo_set_candidates(status,updated_at)")
                con.execute("CREATE INDEX IF NOT EXISTS idx_set_candidate_members_image ON photo_set_candidate_members(image_id)")
                con.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_set_candidates_source_key ON photo_set_candidates(source_session_key) WHERE source_session_key!=''")
                con.execute("""
                CREATE TABLE IF NOT EXISTS photo_set_candidate_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    action TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    undone_at REAL
                )""")
                con.execute("CREATE INDEX IF NOT EXISTS idx_candidate_history_created ON photo_set_candidate_history(created_at DESC)")
                con.execute("INSERT OR IGNORE INTO app_state(key,value,updated_at) VALUES('metadata_ready','0',?)", (time.time(),))
                con.execute("INSERT OR IGNORE INTO app_state(key,value,updated_at) VALUES('metadata_sessions_built','0',?)", (time.time(),))
                con.execute("INSERT OR IGNORE INTO app_state(key,value,updated_at) VALUES('cleanup_prepared_pair_count','0',?)", (time.time(),))
                con.execute("""
                CREATE TABLE IF NOT EXISTS duplicate_clusters (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    cluster_key TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL DEFAULT 'pending',
                    keep_image_id INTEGER,
                    conflict_reason TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    FOREIGN KEY(keep_image_id) REFERENCES images(id)
                )""")
                con.execute("""
                CREATE TABLE IF NOT EXISTS duplicate_cluster_members (
                    cluster_id INTEGER NOT NULL,
                    image_id INTEGER NOT NULL,
                    PRIMARY KEY(cluster_id,image_id),
                    FOREIGN KEY(cluster_id) REFERENCES duplicate_clusters(id) ON DELETE CASCADE,
                    FOREIGN KEY(image_id) REFERENCES images(id)
                )""")
                con.execute("CREATE INDEX IF NOT EXISTS idx_duplicate_members_image ON duplicate_cluster_members(image_id)")
                con.execute("""
                CREATE TABLE IF NOT EXISTS quarantine_moves (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    cluster_id INTEGER NOT NULL,
                    image_id INTEGER NOT NULL,
                    original_path TEXT NOT NULL,
                    quarantine_path TEXT NOT NULL,
                    original_status TEXT NOT NULL DEFAULT 'ok',
                    sha256 TEXT,
                    status TEXT NOT NULL DEFAULT 'moving',
                    moved_at REAL,
                    restored_at REAL,
                    error TEXT NOT NULL DEFAULT '',
                    FOREIGN KEY(cluster_id) REFERENCES duplicate_clusters(id),
                    FOREIGN KEY(image_id) REFERENCES images(id)
                )""")
                con.execute("CREATE INDEX IF NOT EXISTS idx_quarantine_status ON quarantine_moves(status)")
                con.execute("CREATE INDEX IF NOT EXISTS idx_quarantine_original_path ON quarantine_moves(original_path)")
                con.execute("INSERT OR IGNORE INTO app_state(key,value,updated_at) VALUES('visual_pairs_stale','0',?)", (time.time(),))
                con.commit()
                _INITIALIZED_DATABASES.add(key)
                return
            except sqlite3.OperationalError as exc:
                con.close()
                if "locked" in str(exc).lower() and time.monotonic() < deadline:
                    time.sleep(0.25)
                    continue
                raise
            finally:
                try:
                    con.close()
                except Exception:
                    pass


def db_connect():
    db_path = current_workspace() / "catalog.sqlite3"
    _initialize_database(db_path)
    con = sqlite3.connect(db_path, timeout=30, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA busy_timeout=30000")
    con.execute("PRAGMA foreign_keys=ON")
    return con


def get_app_state(con, key: str, default: str = "0") -> str:
    row = con.execute("SELECT value FROM app_state WHERE key=?", (key,)).fetchone()
    return str(row["value"]) if row else default


def set_app_state(con, key: str, value: str) -> None:
    con.execute("""INSERT INTO app_state(key,value,updated_at) VALUES(?,?,?)
        ON CONFLICT(key) DO UPDATE SET value=excluded.value,updated_at=excluded.updated_at""",
        (key, str(value), time.time()))


def exif_summary(img: Image.Image) -> dict:
    out = {}
    try:
        raw = img.getexif()
        wanted = {"DateTime", "DateTimeOriginal", "Make", "Model", "LensModel", "FNumber", "ExposureTime", "ISOSpeedRatings", "FocalLength"}
        for key, value in raw.items():
            name = ExifTags.TAGS.get(key, str(key))
            if name in wanted:
                try:
                    out[name] = str(value)
                except Exception:
                    pass
    except Exception:
        pass
    return out



_METADATA_STOPWORDS = {
    "cosplay", "coser", "写真", "摄影", "portrait", "photo", "photos", "image", "images",
    "model", "modeling", "photography", "picture", "pictures", "jpeg", "jpg", "png", "webp"
}


def _metadata_text(value, limit: int = 1000) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        for encoding in ("utf-8", "utf-16", "latin-1"):
            try:
                return value.decode(encoding, errors="strict").strip("\x00 \t\r\n")[:limit]
            except Exception:
                continue
        return value.decode("utf-8", errors="replace").strip("\x00 \t\r\n")[:limit]
    if isinstance(value, (tuple, list)):
        return ", ".join(_metadata_text(x, 200) for x in value[:30])[:limit]
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, default=str)[:limit]
    # Pillow's IFDRational behaves like a number but is not always JSON serializable.
    try:
        if hasattr(value, "numerator") and hasattr(value, "denominator"):
            denominator = float(value.denominator)
            if denominator:
                return str(float(value.numerator) / denominator)
    except Exception:
        pass
    return str(value).strip()[:limit]


def _read_exif_fields(image) -> dict:
    fields = {}
    try:
        exif = image.getexif()
        for tag_id, value in exif.items():
            name = ExifTags.TAGS.get(tag_id, str(tag_id))
            # GPS coordinates and serial identifiers are intentionally not saved.
            if name.startswith("GPS") or name in {"BodySerialNumber", "LensSerialNumber", "CameraSerialNumber", "SerialNumber", "InternalSerialNumber", "MakerNote", "UserComment"}:
                continue
            fields[name] = _metadata_text(value)
        # Do not read the GPS IFD (0x8825) at all; its internal tag IDs are
        # mapped by a separate table and could otherwise be stored as numeric keys.
        for ifd_id in (0x8769, 0xA005):
            try:
                sub_ifd = exif.get_ifd(ifd_id)
            except Exception:
                sub_ifd = {}
            if not isinstance(sub_ifd, dict):
                continue
            for tag_id, value in sub_ifd.items():
                name = ExifTags.TAGS.get(tag_id, str(tag_id))
                if name.startswith("GPS") or name in {"BodySerialNumber", "LensSerialNumber", "CameraSerialNumber", "SerialNumber", "InternalSerialNumber", "MakerNote", "UserComment"}:
                    continue
                fields[name] = _metadata_text(value)
    except Exception:
        pass
    return fields


def _read_xmp(image) -> dict:
    blobs = []
    info = getattr(image, "info", {}) or {}
    for key in ("xmp", "XML:com.adobe.xmp", "Raw profile type xmp"):
        if key in info:
            blobs.append(info[key])
    for app, data in getattr(image, "applist", []) or []:
        if app == "APP1" and isinstance(data, bytes) and data.startswith(b"http://ns.adobe.com/xap/1.0/\x00"):
            blobs.append(data.split(b"\x00", 1)[1])
    out = defaultdict(list)
    for blob in blobs:
        if isinstance(blob, str):
            raw = blob.encode("utf-8", errors="ignore")
        elif isinstance(blob, bytes):
            raw = blob
        else:
            continue
        if len(raw) > 2_000_000:
            continue
        try:
            root = ET.fromstring(raw)
        except Exception:
            continue
        for element in root.iter():
            local = element.tag.rsplit("}", 1)[-1] if isinstance(element.tag, str) else ""
            text_value = (element.text or "").strip()
            sensitive_local = lambda key: key.casefold().startswith("gps") or "serialnumber" in key.casefold() or key.casefold() in {"makernote", "usercomment"}
            if local and text_value and not sensitive_local(local):
                out[local].append(text_value[:1000])
            # XMP scalar values are frequently XML attributes (e.g. xmp:CreateDate).
            for attr_name, attr_value in getattr(element, "attrib", {}).items():
                attr_local = attr_name.rsplit("}", 1)[-1]
                if attr_local and attr_value and not sensitive_local(attr_local):
                    out[attr_local].append(str(attr_value).strip()[:1000])
            # RDF containers often store dc:title / dc:subject values in nested rdf:li elements.
            if local.lower() in {"title", "description", "subject", "creator", "rights"}:
                for descendant in element.iter():
                    descendant_text = (descendant.text or "").strip()
                    if descendant_text:
                        out[local].append(descendant_text[:500])
    return {k: list(dict.fromkeys(v))[:100] for k, v in out.items()}


def _parse_iptc_iim(data: bytes) -> dict:
    result = defaultdict(list)
    if not isinstance(data, bytes):
        return {}
    names = {
        5: "ObjectName", 25: "Keywords", 55: "DateCreated", 60: "TimeCreated", 80: "ByLine",
        85: "ByLineTitle", 90: "City", 92: "ProvinceState", 95: "Country",
        105: "Headline", 110: "Credit", 115: "Source", 116: "CopyrightNotice", 120: "CaptionAbstract"
    }
    pos = 0
    while pos + 5 <= len(data):
        marker = data.find(b"\x1c", pos)
        if marker < 0 or marker + 5 > len(data):
            break
        record, dataset = data[marker + 1], data[marker + 2]
        length = int.from_bytes(data[marker + 3:marker + 5], "big")
        value_start = marker + 5
        if length & 0x8000:
            count = length & 0x7FFF
            if count < 1 or count > 4 or value_start + count > len(data):
                pos = value_start
                continue
            length = int.from_bytes(data[value_start:value_start + count], "big")
            value_start += count
        end = value_start + length
        if end > len(data):
            break
        if record == 2 and dataset in names:
            raw = data[value_start:end]
            value = raw.decode("utf-8", errors="replace").strip("\x00 \t\r\n")
            if value:
                result[names[dataset]].append(value[:1000])
        pos = end
    return {k: list(dict.fromkeys(v))[:100] for k, v in result.items()}


def _read_iptc(image) -> dict:
    resources = []
    info = getattr(image, "info", {}) or {}
    photoshop = info.get("photoshop")
    if isinstance(photoshop, dict) and 0x0404 in photoshop:
        resources.append(photoshop.get(0x0404))
    if "iptc" in info:
        resources.append(info.get("iptc"))
    # Pillow exposes parsed Photoshop resources for JPEG APP13 files.
    output = defaultdict(list)
    for resource in resources:
        if isinstance(resource, bytes):
            parsed = _parse_iptc_iim(resource)
        elif isinstance(resource, dict):
            parsed = resource
        else:
            parsed = {}
        for key, values in parsed.items():
            if not isinstance(values, (list, tuple)):
                values = [values]
            output[key].extend(_metadata_text(v, 1000) for v in values if _metadata_text(v, 1000))
    return {k: list(dict.fromkeys(v))[:100] for k, v in output.items()}


def _first_meta_value(mapping: dict, keys: tuple[str, ...]) -> str:
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, list):
            value = next((x for x in value if x), "")
        if value:
            return _metadata_text(value, 500)
    return ""


def _parse_capture_datetime(value: str, offset_value: str = ""):
    text_value = _metadata_text(value, 100).strip()
    if not text_value:
        return None
    parsed = None
    iso_candidate = text_value.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(iso_candidate)
    except Exception:
        pass
    if parsed is None:
        # EXIF: YYYY:MM:DD HH:MM:SS, optionally followed by subseconds.
        m = re.search(r"(\d{4})[:\-](\d{2})[:\-](\d{2})[ T](\d{2}):(\d{2}):(\d{2})", text_value)
        if m:
            try:
                parsed = datetime(*(int(x) for x in m.groups()))
            except Exception:
                pass
    if parsed is None:
        compact_date = re.fullmatch(r"(\d{4})(\d{2})(\d{2})", text_value)
        if compact_date:
            try:
                parsed = datetime(*(int(x) for x in compact_date.groups()), 0, 0, 0)
            except Exception:
                pass
    if parsed is None:
        m = re.search(r"(\d{4})[:\-](\d{2})[:\-](\d{2})", text_value)
        if m:
            try:
                parsed = datetime(*(int(x) for x in m.groups()), 0, 0, 0)
            except Exception:
                pass
    if parsed is None:
        return None
    offset = _metadata_text(offset_value, 20).strip()
    if parsed.tzinfo is None and re.fullmatch(r"[+-]\d{2}:?\d{2}", offset):
        compact = offset.replace(":", "")
        sign = 1 if compact[0] == "+" else -1
        minutes = sign * (int(compact[1:3]) * 60 + int(compact[3:5]))
        parsed = parsed.replace(tzinfo=timezone(timedelta(minutes=minutes)))
    return parsed


def extract_photo_metadata(path: Path) -> dict:
    """Read useful EXIF, XMP and IPTC fields without modifying the original image."""
    file_stat = path.stat()
    exif_fields, xmp_fields, iptc_fields = {}, {}, {}
    width = height = None
    with Image.open(path) as image:
        width, height = image.size
        exif_fields = _read_exif_fields(image)
        xmp_fields = _read_xmp(image)
        iptc_fields = _read_iptc(image)
        # PNG/WebP/TIFF textual metadata may be carried in Pillow's info mapping.
        info = getattr(image, "info", {}) or {}
        for key in ("Description", "Comment", "comment", "Title", "Author", "Software", "Copyright"):
            if key in info and key not in xmp_fields:
                xmp_fields[key] = [_metadata_text(info[key], 1000)]
    make = _first_meta_value(exif_fields, ("Make",)) or _first_meta_value(xmp_fields, ("Make", "CameraMake"))
    model = _first_meta_value(exif_fields, ("Model",)) or _first_meta_value(xmp_fields, ("Model", "CameraModel"))
    lens = _first_meta_value(exif_fields, ("LensModel", "Lens", "LensSpecification")) or _first_meta_value(xmp_fields, ("Lens", "LensModel"))
    software = _first_meta_value(exif_fields, ("Software",)) or _first_meta_value(xmp_fields, ("CreatorTool", "Software"))
    creator = _first_meta_value(iptc_fields, ("ByLine",)) or _first_meta_value(xmp_fields, ("creator", "Creator", "Artist")) or _first_meta_value(exif_fields, ("Artist",))
    copyright_value = _first_meta_value(iptc_fields, ("CopyrightNotice",)) or _first_meta_value(xmp_fields, ("rights", "Rights", "Copyright")) or _first_meta_value(exif_fields, ("Copyright",))
    title = _first_meta_value(iptc_fields, ("ObjectName", "Headline")) or _first_meta_value(xmp_fields, ("title", "Title", "Headline"))
    caption = _first_meta_value(iptc_fields, ("CaptionAbstract",)) or _first_meta_value(xmp_fields, ("description", "Description", "Caption"))
    keywords = []
    for source in (iptc_fields.get("Keywords", []), xmp_fields.get("subject", []), xmp_fields.get("Bag", [])):
        values = source if isinstance(source, (list, tuple)) else [source]
        keywords.extend(_metadata_text(v, 200) for v in values if _metadata_text(v, 200))
    keywords = list(dict.fromkeys(keywords))[:100]
    capture_candidates = [
        (exif_fields.get("DateTimeOriginal"), "EXIF DateTimeOriginal", exif_fields.get("OffsetTimeOriginal", "")),
        (exif_fields.get("DateTimeDigitized"), "EXIF DateTimeDigitized", exif_fields.get("OffsetTimeDigitized", "")),
        (exif_fields.get("DateTime"), "EXIF DateTime", ""),
        (_first_meta_value(xmp_fields, ("CreateDate", "DateCreated", "DateTimeOriginal")), "XMP CreateDate/DateCreated", ""),
        (( _first_meta_value(iptc_fields, ("DateCreated",)) + " " + _first_meta_value(iptc_fields, ("TimeCreated",)) ).strip(), "IPTC DateCreated/TimeCreated", ""),
    ]
    capture_dt, capture_source = None, ""
    for candidate, source, offset in capture_candidates:
        capture_dt = _parse_capture_datetime(candidate or "", offset or "")
        if capture_dt:
            capture_source = source
            break
    capture_iso = capture_dt.isoformat(timespec="seconds") if capture_dt else ""
    capture_epoch = capture_dt.timestamp() if capture_dt else None
    # Keep only useful descriptive fields; deliberately omit GPS coordinates and device serial numbers.
    metadata = {
        "exif": exif_fields,
        "xmp": xmp_fields,
        "iptc": iptc_fields,
        "file": {"name": path.name, "extension": path.suffix.lower(), "size": file_stat.st_size,
                 "modified_time": datetime.fromtimestamp(file_stat.st_mtime).isoformat(timespec="seconds"),
                 "width": width, "height": height, "directory": str(path.parent)},
        "capture_time": capture_iso,
        "capture_source": capture_source,
        "camera_make": make, "camera_model": model, "lens_model": lens,
        "software": software, "creator": creator, "copyright": copyright_value,
        "title": title, "caption": caption, "keywords": keywords,
    }
    return {
        "metadata_json": json.dumps(metadata, ensure_ascii=False, default=str),
        "capture_time": capture_iso, "capture_epoch": capture_epoch, "capture_source": capture_source,
        "camera_make": make, "camera_model": model, "lens_model": lens, "software": software,
        "creator": creator, "copyright": copyright_value, "title": title, "caption": caption,
        "keywords_json": json.dumps(keywords, ensure_ascii=False), "source_folder": str(path.parent),
        "has_exif": int(bool(exif_fields)), "has_xmp": int(bool(xmp_fields)), "has_iptc": int(bool(iptc_fields)),
        "file_size": file_stat.st_size, "file_mtime": file_stat.st_mtime,
        "status": "ok" if (exif_fields or xmp_fields or iptc_fields) else "no_metadata",
        "error": "", "analyzed_at": time.time()
    }


def metadata_worker(workspace: Path):
    con = None
    try:
        set_workspace(workspace)
        con = db_connect()
        rows = con.execute("SELECT id,path,size,mtime FROM images WHERE status!='quarantined' ORDER BY id").fetchall()
        with METADATA_LOCK:
            METADATA_STATE.update({"total": len(rows), "processed": 0, "cached": 0, "errors": 0,
                                   "current": "", "message": "正在读取图片附属信息"})
        set_app_state(con, "metadata_ready", "0")
        set_app_state(con, "metadata_sessions_built", "0")
        # Existing visual-pair rows were built using prior metadata grouping.
        # Mark them stale now, but keep the reusable DINOv2 feature vectors.
        set_app_state(con, "visual_pairs_stale", "1")
        con.execute("DELETE FROM metadata_sessions")
        con.commit()
        for row in rows:
            with METADATA_LOCK:
                if METADATA_STATE["stop"]:
                    METADATA_STATE["message"] = "元数据分析已停止；已完成记录已保存，可以续算"
                    break
                METADATA_STATE["current"] = row["path"]
            existing = con.execute("SELECT file_size,file_mtime,status FROM photo_metadata WHERE image_id=?", (row["id"],)).fetchone()
            if existing and existing["file_size"] == row["size"] and existing["file_mtime"] == row["mtime"] and existing["status"] in {"ok", "no_metadata"}:
                with METADATA_LOCK:
                    METADATA_STATE["cached"] += 1
                    METADATA_STATE["processed"] += 1
                continue
            try:
                path = Path(row["path"])
                if not path.is_file():
                    raise FileNotFoundError("原图不存在")
                stat = path.stat()
                if stat.st_size != row["size"] or stat.st_mtime != row["mtime"]:
                    raise RuntimeError("文件大小或修改时间与图片库记录不一致，请先重新扫描")
                details = extract_photo_metadata(path)
                columns = ["image_id"] + list(details.keys())
                placeholders = ",".join("?" for _ in columns)
                updates = ",".join(f"{c}=excluded.{c}" for c in details)
                values = [row["id"]] + list(details.values())
                with DB_LOCK:
                    con.execute(f"INSERT INTO photo_metadata({','.join(columns)}) VALUES({placeholders}) ON CONFLICT(image_id) DO UPDATE SET {updates}", values)
            except Exception as exc:
                with METADATA_LOCK:
                    METADATA_STATE["errors"] += 1
                error_details = {"metadata_json": "{}", "status": "error", "error": f"{type(exc).__name__}: {exc}"[:500],
                                 "file_size": row["size"], "file_mtime": row["mtime"], "analyzed_at": time.time()}
                cols = ["image_id"] + list(error_details.keys())
                with DB_LOCK:
                    con.execute(f"INSERT INTO photo_metadata({','.join(cols)}) VALUES({','.join('?' for _ in cols)}) ON CONFLICT(image_id) DO UPDATE SET " + ",".join(f"{c}=excluded.{c}" for c in error_details), [row["id"]] + list(error_details.values()))
            with METADATA_LOCK:
                METADATA_STATE["processed"] += 1
            if METADATA_STATE["processed"] % 25 == 0:
                con.commit()
        con.commit()
        with METADATA_LOCK:
            stopped = METADATA_STATE["stop"]
        if not stopped and METADATA_STATE["processed"] == METADATA_STATE["total"]:
            set_app_state(con, "metadata_ready", "1")
            set_app_state(con, "metadata_sessions_built", "0")
            set_app_state(con, "visual_pairs_stale", "1")
            con.commit()
            with METADATA_LOCK:
                METADATA_STATE["message"] = "元数据分析完成；请查看统计并生成拍摄批次候选"
        elif not stopped:
            with METADATA_LOCK:
                METADATA_STATE["message"] = "元数据分析未完整完成；可以重新启动并续算"
    except Exception as exc:
        with METADATA_LOCK:
            METADATA_STATE["message"] = f"元数据分析失败：{type(exc).__name__}: {exc}"
    finally:
        if con is not None:
            con.close()
        with METADATA_LOCK:
            METADATA_STATE["running"] = False
            METADATA_STATE["finished"] = time.time()


def _normalise_metadata_label(value: str) -> str:
    value = _metadata_text(value, 300).casefold()
    value = re.sub(r"\s+", " ", value).strip(" .,_-;:|/\\")
    return value


def _make_metadata_group(kind: str, members: list[sqlite3.Row], label: str, confidence: str,
                         score: float, reasons: list[str], start_time: str = "", end_time: str = "") -> dict:
    ids = sorted(int(row["image_id"]) for row in members)
    key = hashlib.sha1((kind + ":" + ",".join(map(str, ids))).encode("utf-8")).hexdigest()
    return {"session_key": key, "kind": kind, "label": label, "start_time": start_time,
            "end_time": end_time, "member_count": len(ids), "confidence": confidence,
            "score": float(score), "reasons": reasons, "image_ids": ids}


def build_metadata_groups(con: sqlite3.Connection, min_gap_minutes: int, max_gap_minutes: int) -> dict:
    rows = con.execute("""SELECT m.*,i.id AS image_id,i.name,i.path,i.ext,i.size,i.width,i.height
        FROM photo_metadata m JOIN images i ON i.id=m.image_id
        WHERE i.status!='quarantined' AND m.status IN ('ok','no_metadata') ORDER BY m.capture_epoch""").fetchall()
    groups = []
    timed = [row for row in rows if row["capture_epoch"] is not None]
    timed.sort(key=lambda r: (float(r["capture_epoch"]), int(r["image_id"])))
    clusters, current = [], []
    for row in timed:
        ts = float(row["capture_epoch"])
        if current:
            first_ts = float(current[0]["capture_epoch"])
            prev_ts = float(current[-1]["capture_epoch"])
            gap = (ts - prev_ts) / 60.0
            span = (ts - first_ts) / 60.0
            # Connect adjacent photos only when their time difference falls
            # inside the user's [minimum, maximum] interval. Also cap the
            # entire cluster span at max_gap_minutes to prevent chain growth.
            if (gap < min_gap_minutes or gap > max_gap_minutes
                    or span > max_gap_minutes or len(current) >= 250):
                if len(current) >= 2:
                    clusters.append(current)
                current = []
        current.append(row)
    if len(current) >= 2:
        clusters.append(current)
    for cluster in clusters:
        start_dt = datetime.fromtimestamp(float(cluster[0]["capture_epoch"]))
        end_dt = datetime.fromtimestamp(float(cluster[-1]["capture_epoch"]))
        span = max(0.0, (float(cluster[-1]["capture_epoch"]) - float(cluster[0]["capture_epoch"])) / 60.0)
        camera_values = [r["camera_model"].strip().casefold() for r in cluster if r["camera_model"]]
        camera_consensus = max((camera_values.count(x) for x in set(camera_values)), default=0) / max(1, len(cluster))
        folder_values = [str(r["source_folder"]).casefold() for r in cluster if r["source_folder"]]
        folder_consensus = max((folder_values.count(x) for x in set(folder_values)), default=0) / max(1, len(cluster))
        reasons = [f"相邻照片时间差在 {min_gap_minutes}～{max_gap_minutes} 分钟之间；整组跨度约 {span:.1f} 分钟"]
        if camera_consensus >= 0.7:
            reasons.append("多数照片记录了相同相机型号")
        if folder_consensus >= 0.7:
            reasons.append("多数照片来自同一来源目录")
        if span <= 15 and len(cluster) >= 3:
            confidence, score = "较强批次线索", 0.85
        elif span <= 45:
            confidence, score = "中等批次线索", 0.65
        else:
            confidence, score = "较弱批次线索", 0.40
        groups.append(_make_metadata_group("time_batch", cluster,
            f"拍摄时间批次：{start_dt:%Y-%m-%d %H:%M} — {end_dt:%H:%M}",
            confidence, score, reasons, start_dt.isoformat(timespec="minutes"), end_dt.isoformat(timespec="minutes")))

    # Shared IPTC/XMP title/keyword is useful evidence, but only emitted for reasonably specific values.
    title_map = defaultdict(list)
    keyword_map = defaultdict(list)
    for row in rows:
        if row["title"]:
            value = _normalise_metadata_label(row["title"])
            if len(value) >= 4:
                title_map[value].append(row)
        try:
            keywords = json.loads(row["keywords_json"] or "[]")
        except Exception:
            keywords = []
        for keyword in keywords:
            value = _normalise_metadata_label(keyword)
            if len(value) >= 3 and value not in _METADATA_STOPWORDS:
                keyword_map[value].append(row)
    for value, members in title_map.items():
        if 2 <= len(members) <= 30:
            groups.append(_make_metadata_group("shared_title", members, f"共同标题：{value}", "弱辅助线索", 0.30,
                                               ["多张图片含有相同 IPTC/XMP 标题；标题可能来自同一作品，也可能是通用标签"]))
    for value, members in keyword_map.items():
        unique = {int(r["image_id"]): r for r in members}
        if 2 <= len(unique) <= 30:
            groups.append(_make_metadata_group("shared_keyword", list(unique.values()), f"共同关键词：{value}", "弱辅助线索", 0.25,
                                               ["多张图片含有相同 IPTC/XMP 关键词；仅作为检索线索，不代表同一套写真"]))

    source_root = get_app_state(con, "source_root", "")
    folder_map = defaultdict(list)
    for row in rows:
        # Directory hints are only useful for nested source folders, not one flat root containing the whole library.
        folder = str(row["source_folder"] or "")
        if folder and source_root and Path(folder).resolve() != Path(source_root).resolve():
            folder_map[folder.casefold()].append(row)
    for folder, members in folder_map.items():
        if 2 <= len(members) <= 60:
            folder_name = Path(members[0]["source_folder"]).name or members[0]["source_folder"]
            groups.append(_make_metadata_group("folder_hint", members, f"同一子目录：{folder_name}", "弱辅助线索", 0.20,
                                               ["图片来自同一个子目录；来源目录不一定对应同一套写真"]))

    # Deduplicate identical memberships when the same values were repeated in metadata.
    unique_groups = {}
    for group in groups:
        key = (group["kind"], tuple(group["image_ids"]))
        if key not in unique_groups:
            unique_groups[key] = group
    groups = list(unique_groups.values())
    with DB_LOCK:
        con.execute("DELETE FROM metadata_sessions")
        for group in groups:
            cur = con.execute("""INSERT INTO metadata_sessions(session_key,kind,label,start_time,end_time,member_count,confidence,score,reasons_json,created_at)
                VALUES(?,?,?,?,?,?,?,?,?,?)""",
                (group["session_key"], group["kind"], group["label"], group["start_time"], group["end_time"],
                 group["member_count"], group["confidence"], group["score"], json.dumps(group["reasons"], ensure_ascii=False), time.time()))
            sid = cur.lastrowid
            con.executemany("INSERT INTO metadata_session_members(session_id,image_id) VALUES(?,?)",
                            [(sid, image_id) for image_id in group["image_ids"]])
        set_app_state(con, "metadata_sessions_built", "1")
        set_app_state(con, "visual_pairs_stale", "1")
        con.commit()
    return {"groups": len(groups), "time_batches": sum(g["kind"] == "time_batch" for g in groups),
            "title_groups": sum(g["kind"] == "shared_title" for g in groups),
            "keyword_groups": sum(g["kind"] == "shared_keyword" for g in groups),
            "folder_groups": sum(g["kind"] == "folder_hint" for g in groups),
            "memberships": sum(g["member_count"] for g in groups)}


def _cache_key(path: Path) -> str:
    st = path.stat()
    return hashlib.sha1(f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8", "ignore")).hexdigest()


def make_thumb(path: Path, cache_dir: Path) -> Optional[Path]:
    try:
        dest = cache_dir / f"{_cache_key(path)}.jpg"
        if dest.exists():
            return dest
        with Image.open(path) as im:
            im.seek(0)
            im = ImageOps.exif_transpose(im)
            im.thumbnail((360, 260))
            if im.mode not in ("RGB", "L"):
                bg = Image.new("RGB", im.size, "white")
                if "A" in im.getbands():
                    bg.paste(im, mask=im.getchannel("A"))
                else:
                    bg.paste(im.convert("RGB"))
                im = bg
            elif im.mode == "L":
                im = im.convert("RGB")
            im.save(dest, "JPEG", quality=82, optimize=True)
        return dest
    except Exception:
        return None


def scan_worker(source: Path, workspace: Path):
    con = None
    pair_results_invalidated = False
    visual_results_invalidated = False
    metadata_invalidated = False
    try:
        set_workspace(workspace)
        cache = workspace / "thumbnails"
        con = db_connect()
        for root, dirs, names in os.walk(source, followlinks=False):
            dirs[:] = [d for d in dirs if not (Path(root) / d).is_symlink()]
            for name in names:
                with SCAN_LOCK:
                    if SCAN_STATE["stop"]:
                        if con is not None:
                            con.commit()
                        SCAN_STATE["message"] = "扫描已由用户停止"
                        return
                p = Path(root) / name
                if p.suffix.lower() not in SUPPORTED:
                    continue
                with SCAN_LOCK:
                    SCAN_STATE["current"] = str(p)
                try:
                    st = p.stat()
                    width = height = None
                    exif = {}
                    status = "ok"
                    try:
                        with Image.open(p) as im:
                            width, height = im.size
                            exif = exif_summary(im)
                        make_thumb(p, cache)
                    except Exception:
                        status = "无法解码缩略图"
                    canonical = str(p.resolve())
                    quarantined = con.execute("SELECT 1 FROM quarantine_moves WHERE original_path=? AND status='moved' LIMIT 1", (canonical,)).fetchone()
                    if quarantined:
                        continue
                    with DB_LOCK:
                        old = con.execute("SELECT size, mtime FROM images WHERE path=?", (canonical,)).fetchone()
                        if old is None:
                            con.execute("""INSERT INTO images(path,name,ext,size,mtime,width,height,exif_json,status,scanned_at)
                            VALUES(?,?,?,?,?,?,?,?,?,?)""",
                            (canonical, name, p.suffix.lower(), st.st_size, st.st_mtime, width, height,
                             json.dumps(exif, ensure_ascii=False), status, time.time()))
                            SCAN_STATE["added"] += 1
                            if not metadata_invalidated:
                                con.execute("DELETE FROM metadata_sessions")
                                set_app_state(con, "metadata_ready", "0")
                                set_app_state(con, "metadata_sessions_built", "0")
                                metadata_invalidated = True
                            if not pair_results_invalidated:
                                con.execute("DELETE FROM near_pairs")
                                pair_results_invalidated = True
                            if not visual_results_invalidated:
                                con.execute("DELETE FROM visual_pairs")
                                visual_results_invalidated = True
                        elif old["size"] != st.st_size or old["mtime"] != st.st_mtime:
                            con.execute("""UPDATE images SET name=?,ext=?,size=?,mtime=?,width=?,height=?,exif_json=?,status=?,scanned_at=?,
                            sha256=NULL,dhash=NULL,hash_status=NULL,hash_size=NULL,hash_mtime=NULL,hashed_at=NULL WHERE path=?""",
                            (name, p.suffix.lower(), st.st_size, st.st_mtime,
                             width, height, json.dumps(exif, ensure_ascii=False), status, time.time(), canonical))
                            changed_id = con.execute("SELECT id FROM images WHERE path=?", (canonical,)).fetchone()[0]
                            con.execute("DELETE FROM near_pair_exclusions WHERE image_a=? OR image_b=?", (changed_id, changed_id))
                            if not metadata_invalidated:
                                con.execute("DELETE FROM metadata_sessions")
                                set_app_state(con, "metadata_ready", "0")
                                set_app_state(con, "metadata_sessions_built", "0")
                                metadata_invalidated = True
                            con.execute("DELETE FROM visual_features WHERE image_id=?", (changed_id,))
                            if not pair_results_invalidated:
                                con.execute("DELETE FROM near_pairs")
                                pair_results_invalidated = True
                            if not visual_results_invalidated:
                                con.execute("DELETE FROM visual_pairs")
                                visual_results_invalidated = True
                    SCAN_STATE["scanned"] += 1
                    if SCAN_STATE["scanned"] % 50 == 0:
                        con.commit()
                except Exception:
                    SCAN_STATE["errors"] += 1
        con.commit()
        SCAN_STATE["message"] = "扫描完成"
    except Exception as e:
        SCAN_STATE["message"] = f"扫描失败：{e}"
    finally:
        # Invalidate old pair/feature results even when the user stops scanning early.
        if con is not None:
            if pair_results_invalidated:
                set_app_state(con, "near_similarity_ready", "0")
                set_app_state(con, "near_review_completed", "0")
                set_app_state(con, "near_similarity_truncated", "0")
                set_app_state(con, "cleanup_prepared_pair_count", "0")
                con.execute("UPDATE duplicate_clusters SET status='stale' WHERE status IN ('pending','partial','conflict')")
                con.commit()
                SIMILARITY_STATE["message"] = "图片库有变化，旧的近似图片候选已清空，请重新分析"
                SIMILARITY_STATE["pairs"] = 0
            if visual_results_invalidated:
                VISUAL_STATE["message"] = "图片库有变化，旧的视觉相似候选已清空，请重新计算视觉特征"
                VISUAL_STATE["pairs"] = 0
            if metadata_invalidated:
                set_app_state(con, "visual_pairs_stale", "1")
                con.commit()
                with METADATA_LOCK:
                    METADATA_STATE["message"] = "图片库有变化，请重新分析图片附属信息"
            con.close()
        with SCAN_LOCK:
            SCAN_STATE["running"] = False
            SCAN_STATE["finished"] = time.time()


def calculate_dhash(path: Path) -> Optional[str]:
    """64-bit difference hash; fast visual-near-duplicate heuristic, not a photoset classifier."""
    try:
        with Image.open(path) as im:
            im.seek(0)
            im = ImageOps.exif_transpose(im).convert("L")
            resampling = getattr(Image, "Resampling", Image).LANCZOS
            im = im.resize((9, 8), resampling)
            px = list(im.getdata())
        bits = 0
        for y in range(8):
            row = y * 9
            for x in range(8):
                bits = (bits << 1) | (1 if px[row + x] > px[row + x + 1] else 0)
        return f"{bits:016x}"
    except Exception:
        return None


def calculate_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_worker(workspace: Path):
    con = None
    try:
        set_workspace(workspace)
        con = db_connect()
        rows = con.execute("""SELECT id,path,size,mtime,sha256,hash_status,hash_size,hash_mtime
            FROM images WHERE status!='quarantined' ORDER BY id""").fetchall()
        pending = [r for r in rows if r["sha256"] is None or r["hash_size"] != r["size"] or r["hash_mtime"] != r["mtime"]]
        total_bytes = sum(max(0, int(r["size"] or 0)) for r in pending)
        with HASH_LOCK:
            HASH_STATE.update({"processed": 0, "total": len(pending), "bytes_processed": 0,
                               "bytes_total": total_bytes, "errors": 0, "current": "",
                               "message": "正在计算文件指纹", "started": time.time(), "finished": None})
        for row in pending:
            with HASH_LOCK:
                if HASH_STATE["stop"]:
                    HASH_STATE["message"] = "指纹计算已由用户停止"
                    break
                HASH_STATE["current"] = row["path"]
            path = Path(row["path"])
            try:
                if not path.is_file():
                    raise FileNotFoundError("源文件不存在")
                st = path.stat()
                if st.st_size != row["size"] or st.st_mtime != row["mtime"]:
                    with DB_LOCK:
                        con.execute("UPDATE images SET hash_status=? WHERE id=?", ("文件与扫描记录不一致，请重新扫描", row["id"]))
                    HASH_STATE["errors"] += 1
                else:
                    sha = calculate_sha256(path)
                    dhash = calculate_dhash(path)
                    status = "ok" if dhash is not None else "仅完成文件哈希，无法读取图像"
                    with DB_LOCK:
                        con.execute("""UPDATE images SET sha256=?,dhash=?,hash_status=?,hash_size=?,hash_mtime=?,hashed_at=? WHERE id=?""",
                                    (sha, dhash, status, st.st_size, st.st_mtime, time.time(), row["id"]))
                con.commit()
            except Exception as exc:
                with DB_LOCK:
                    con.execute("UPDATE images SET hash_status=?,hash_size=size,hash_mtime=mtime,hashed_at=? WHERE id=?",
                                (f"失败：{str(exc)[:160]}", time.time(), row["id"]))
                    con.commit()
                HASH_STATE["errors"] += 1
            with HASH_LOCK:
                HASH_STATE["processed"] += 1
                HASH_STATE["bytes_processed"] += max(0, int(row["size"] or 0))
        if HASH_STATE["message"] == "正在计算文件指纹":
            HASH_STATE["message"] = "指纹计算完成"
    except Exception as exc:
        HASH_STATE["message"] = f"指纹计算失败：{exc}"
    finally:
        if con is not None:
            con.close()
        with HASH_LOCK:
            HASH_STATE["running"] = False
            HASH_STATE["finished"] = time.time()


def _split_hash_segments(bit_count: int) -> list[tuple[int, int]]:
    """Return (shift, width) segments that partition 64 bits into bit_count+1 bands."""
    parts = bit_count + 1
    base, extra = divmod(64, parts)
    result = []
    low = 0
    for i in range(parts):
        width = base + (1 if i < extra else 0)
        result.append((low, width))
        low += width
    return result


def similarity_worker(workspace: Path, threshold: int):
    con = None
    try:
        set_workspace(workspace)
        con = db_connect()
        rows = con.execute("SELECT id,dhash,sha256 FROM images WHERE dhash IS NOT NULL AND status!='quarantined' ORDER BY id").fetchall()
        if len(rows) < 2:
            SIMILARITY_STATE["message"] = "可比较的图片不足两张，请先计算指纹"
            return
        SIMILARITY_STATE.update({"processed": 0, "total": len(rows), "pairs": 0,
                                 "skipped_buckets": 0, "truncated": False,
                                 "threshold": threshold, "message": "正在建立近似图片索引",
                                 "started": time.time(), "finished": None})
        segments = _split_hash_segments(threshold)
        buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
        values = [int(r["dhash"], 16) for r in rows]
        for index, value in enumerate(values):
            for band, (shift, width) in enumerate(segments):
                key = (band, (value >> shift) & ((1 << width) - 1))
                buckets[key].append(index)

        with DB_LOCK:
            con.execute("DELETE FROM near_pairs")
            con.commit()
        inserted = 0
        max_pairs = 20000
        skipped_large_buckets = {key for key, items in buckets.items() if len(items) > 1200}
        SIMILARITY_STATE["skipped_buckets"] = len(skipped_large_buckets)
        now = time.time()
        batch = []
        for index, row in enumerate(rows):
            with SIMILARITY_LOCK:
                if SIMILARITY_STATE["stop"]:
                    SIMILARITY_STATE["message"] = "近似图片分析已由用户停止"
                    break
            value = values[index]
            candidates: set[int] = set()
            for band, (shift, width) in enumerate(segments):
                key = (band, (value >> shift) & ((1 << width) - 1))
                if key in skipped_large_buckets:
                    continue
                candidates.update(buckets[key])
            for other in candidates:
                if other <= index:
                    continue
                # Exact-file duplicates are reported in their own section.
                if row["sha256"] and rows[other]["sha256"] == row["sha256"]:
                    continue
                distance = (value ^ values[other]).bit_count()
                if distance <= threshold:
                    batch.append((min(row["id"], rows[other]["id"]), max(row["id"], rows[other]["id"]), distance, now))
                    if len(batch) >= 500:
                        with DB_LOCK:
                            con.executemany("INSERT OR REPLACE INTO near_pairs(image_a,image_b,distance,created_at) VALUES(?,?,?,?)", batch)
                            con.commit()
                        inserted += len(batch)
                        batch.clear()
                        if inserted >= max_pairs:
                            SIMILARITY_STATE["truncated"] = True
                            break
            with SIMILARITY_LOCK:
                SIMILARITY_STATE["processed"] = index + 1
                SIMILARITY_STATE["pairs"] = inserted + len(batch)
            if inserted >= max_pairs:
                break
        if batch:
            with DB_LOCK:
                con.executemany("INSERT OR REPLACE INTO near_pairs(image_a,image_b,distance,created_at) VALUES(?,?,?,?)", batch[:max(0, max_pairs-inserted)])
                con.commit()
            inserted += min(len(batch), max(0, max_pairs-inserted))
        SIMILARITY_STATE["pairs"] = inserted
        stopped = bool(SIMILARITY_STATE.get("stop"))
        truncated = bool(SIMILARITY_STATE.get("truncated"))
        if not stopped and not truncated:
            set_app_state(con, "near_similarity_ready", "1")
            set_app_state(con, "near_review_completed", "0")
            set_app_state(con, "near_similarity_truncated", "0")
            con.commit()
        elif truncated:
            set_app_state(con, "near_similarity_ready", "0")
            set_app_state(con, "near_review_completed", "0")
            set_app_state(con, "near_similarity_truncated", "1")
            con.commit()
        if stopped:
            set_app_state(con, "near_similarity_ready", "0")
            set_app_state(con, "near_review_completed", "0")
            con.commit()
        if SIMILARITY_STATE["message"] == "正在建立近似图片索引":
            SIMILARITY_STATE["message"] = "近似图片分析完成"
        if truncated:
            SIMILARITY_STATE["message"] += "（结果达到 20000 对上限，展示部分结果；不能标记本阶段完成）"
    except Exception as exc:
        SIMILARITY_STATE["message"] = f"近似图片分析失败：{exc}"
    finally:
        if con is not None:
            con.close()
        with SIMILARITY_LOCK:
            SIMILARITY_STATE["running"] = False
            SIMILARITY_STATE["finished"] = time.time()


def image_to_dict(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"], "name": row["name"], "path": row["path"],
        "ext": row["ext"], "size": row["size"], "width": row["width"],
        "height": row["height"], "exif": json.loads(row["exif_json"] or "{}"),
        "status": row["status"], "thumb": f"/api/thumb/{row['id']}"
    }


@app.get("/", response_class=HTMLResponse)
def home():
    return HTMLResponse((ROOT / "app" / "index.html").read_text(encoding="utf-8"))


@app.post("/api/workspace/select")
def select_workspace(req: WorkspaceSelectRequest):
    if SCAN_STATE["running"] or HASH_STATE["running"] or SIMILARITY_STATE["running"] or VISUAL_STATE["running"] or METADATA_STATE["running"] or OUTFIT_STATE["running"]:
        raise HTTPException(409, "当前有后台任务运行，请结束任务后再切换工作目录")
    path = Path(req.workspace).expanduser().resolve()
    db_path = path / "catalog.sqlite3"
    if not db_path.is_file():
        raise HTTPException(404, "这个目录中没有找到 catalog.sqlite3，请确认是否选择了之前的工作目录")
    set_workspace(path)
    con = db_connect()
    try:
        row = con.execute("SELECT COUNT(*) AS count,COALESCE(SUM(size),0) AS bytes FROM images").fetchone()
        return {"ok": True, "workspace": str(path), "count": row["count"], "bytes": row["bytes"]}
    finally:
        con.close()


@app.get("/api/status")
def status():
    with SCAN_LOCK:
        return dict(SCAN_STATE)


@app.post("/api/scan")
def start_scan(req: ScanRequest):
    source = Path(req.source).expanduser()
    if not source.exists() or not source.is_dir():
        raise HTTPException(400, "图片源目录不存在或不是文件夹")
    source = source.resolve()
    workspace = Path(req.workspace).expanduser().resolve() if req.workspace else current_workspace()
    if workspace == source or source in workspace.parents:
        raise HTTPException(400, "工作目录不能位于图片源目录内部")
    if HASH_STATE["running"] or SIMILARITY_STATE["running"] or VISUAL_STATE["running"] or METADATA_STATE["running"]:
        raise HTTPException(409, "请等待指纹、近似图片、元数据或视觉分析任务结束")
    set_workspace(workspace)
    try:
        state_con = db_connect()
        try:
            set_app_state(state_con, "source_root", str(source))
            state_con.commit()
        finally:
            state_con.close()
    except Exception:
        pass
    with SCAN_LOCK:
        if SCAN_STATE["running"]:
            raise HTTPException(409, "当前已有扫描任务")
        SCAN_STATE.update({"running": True, "stop": False, "scanned": 0, "added": 0,
            "errors": 0, "current": "", "started": time.time(), "finished": None,
            "source": str(source), "message": "正在扫描"})
    threading.Thread(target=scan_worker, args=(source, workspace), daemon=True).start()
    return {"ok": True, "source": str(source), "workspace": str(workspace)}


@app.post("/api/stop")
def stop_scan():
    with SCAN_LOCK:
        if SCAN_STATE["running"]:
            SCAN_STATE["stop"] = True
            SCAN_STATE["message"] = "正在停止……"
    return {"ok": True}


@app.get("/api/images")
def images(page: int = 1, page_size: int = 60, q: str = "", show_quarantined: bool = False):
    page = max(1, page)
    page_size = min(120, max(1, page_size))
    con = db_connect()
    try:
        clauses = []
        args: list = []
        if not show_quarantined:
            clauses.append("status!='quarantined'")
        if q:
            clauses.append("(name LIKE ? OR path LIKE ?)")
            args.extend([f"%{q}%", f"%{q}%"])
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        total = con.execute(f"SELECT COUNT(*) FROM images {where}", args).fetchone()[0]
        rows = con.execute(f"SELECT * FROM images {where} ORDER BY id DESC LIMIT ? OFFSET ?",
                           args + [page_size, (page - 1) * page_size]).fetchall()
        return {"total": total, "page": page, "page_size": page_size,
                "items": [image_to_dict(row) for row in rows]}
    finally:
        con.close()


@app.get("/api/thumb/{image_id}")
def thumbnail(image_id: int):
    con = db_connect()
    try:
        row = con.execute("SELECT path FROM images WHERE id=?", (image_id,)).fetchone()
        if not row:
            raise HTTPException(404, "图片记录不存在")
        path = Path(row["path"])
        thumb = make_thumb(path, current_workspace() / "thumbnails")
        if not thumb:
            raise HTTPException(404, "无法生成缩略图")
        return FileResponse(thumb, media_type="image/jpeg")
    finally:
        con.close()


@app.get("/api/summary")
def summary():
    con = db_connect()
    try:
        row = con.execute("SELECT COUNT(*) n, COALESCE(SUM(size),0) bytes FROM images WHERE status!='quarantined'").fetchone()
        quarantined = con.execute("SELECT COUNT(*) FROM images WHERE status='quarantined'").fetchone()[0]
        hashed = con.execute("SELECT COUNT(*) FROM images WHERE sha256 IS NOT NULL AND status!='quarantined'").fetchone()[0]
        exact_groups = con.execute("SELECT COUNT(*) FROM (SELECT sha256 FROM images WHERE sha256 IS NOT NULL AND status!='quarantined' GROUP BY sha256 HAVING COUNT(*)>1)").fetchone()[0]
        groups = con.execute("SELECT COUNT(*) FROM photo_groups g WHERE NOT EXISTS (SELECT 1 FROM photo_group_merge_map mm WHERE mm.source_group_id=g.id)").fetchone()[0]
        return {"count": row["n"], "bytes": row["bytes"], "hashed": hashed,
                "quarantined": quarantined, "exact_duplicate_groups": exact_groups, "photo_groups": groups}
    finally:
        con.close()


@app.get("/api/hash/status")
def hash_status():
    with HASH_LOCK:
        return dict(HASH_STATE)


@app.post("/api/hash/start")
def start_hash():
    if SCAN_STATE["running"] or SIMILARITY_STATE["running"] or VISUAL_STATE["running"] or METADATA_STATE["running"]:
        raise HTTPException(409, "请等待当前后台任务结束")
    with HASH_LOCK:
        if HASH_STATE["running"]:
            raise HTTPException(409, "指纹计算已经在运行")
        HASH_STATE.update({"running": True, "stop": False, "processed": 0, "total": 0,
            "bytes_processed": 0, "bytes_total": 0, "errors": 0, "current": "",
            "started": time.time(), "finished": None, "message": "准备计算指纹"})
    workspace = current_workspace()
    threading.Thread(target=hash_worker, args=(workspace,), daemon=True).start()
    return {"ok": True}


@app.post("/api/hash/stop")
def stop_hash():
    with HASH_LOCK:
        if HASH_STATE["running"]:
            HASH_STATE["stop"] = True
            HASH_STATE["message"] = "正在停止指纹计算……"
    return {"ok": True}


@app.get("/api/similarity/status")
def similarity_status():
    with SIMILARITY_LOCK:
        return dict(SIMILARITY_STATE)


@app.post("/api/similarity/start")
def start_similarity(req: SimilarityRequest):
    if SCAN_STATE["running"] or HASH_STATE["running"] or VISUAL_STATE["running"] or METADATA_STATE["running"]:
        raise HTTPException(409, "请等待扫描、指纹、元数据或视觉特征计算结束")
    con = db_connect()
    try:
        total = con.execute("SELECT COUNT(*) FROM images WHERE status!='quarantined'").fetchone()[0]
        ready = con.execute("SELECT COUNT(*) FROM images WHERE dhash IS NOT NULL AND status!='quarantined'").fetchone()[0]
        set_app_state(con, "near_similarity_ready", "0")
        set_app_state(con, "near_review_completed", "0")
        set_app_state(con, "near_similarity_truncated", "0")
        set_app_state(con, "cleanup_prepared_pair_count", "0")
        con.execute("UPDATE duplicate_clusters SET status='stale' WHERE status IN ('pending','partial','conflict')")
        con.commit()
    finally:
        con.close()
    if total == 0 or ready < 2:
        raise HTTPException(400, "请先扫描图片并计算文件指纹（至少需要两张可读取图片）")
    with SIMILARITY_LOCK:
        if SIMILARITY_STATE["running"]:
            raise HTTPException(409, "近似图片分析已经在运行")
        SIMILARITY_STATE.update({"running": True, "stop": False, "processed": 0, "total": 0,
            "pairs": 0, "skipped_buckets": 0, "truncated": False,
            "threshold": req.threshold, "started": time.time(), "finished": None,
            "message": "准备分析近似图片"})
    workspace = current_workspace()
    threading.Thread(target=similarity_worker, args=(workspace, req.threshold), daemon=True).start()
    return {"ok": True, "threshold": req.threshold}


@app.post("/api/similarity/stop")
def stop_similarity():
    with SIMILARITY_LOCK:
        if SIMILARITY_STATE["running"]:
            SIMILARITY_STATE["stop"] = True
            SIMILARITY_STATE["message"] = "正在停止近似图片分析……"
    return {"ok": True}


@app.get("/api/duplicates/exact")
def exact_duplicates(page: int = 1, page_size: int = 30):
    page = max(1, page)
    page_size = min(100, max(1, page_size))
    con = db_connect()
    try:
        total = con.execute("SELECT COUNT(*) FROM (SELECT sha256 FROM images WHERE sha256 IS NOT NULL AND status!='quarantined' GROUP BY sha256 HAVING COUNT(*)>1)").fetchone()[0]
        groups = con.execute("""SELECT sha256,COUNT(*) AS amount FROM images WHERE sha256 IS NOT NULL AND status!='quarantined'
            GROUP BY sha256 HAVING COUNT(*)>1 ORDER BY amount DESC,sha256 LIMIT ? OFFSET ?""",
            (page_size, (page - 1) * page_size)).fetchall()
        items = []
        for group in groups:
            members = con.execute("SELECT * FROM images WHERE sha256=? AND status!='quarantined' ORDER BY id", (group["sha256"],)).fetchall()
            items.append({"sha256": group["sha256"], "count": group["amount"],
                          "items": [image_to_dict(r) for r in members]})
        return {"total": total, "page": page, "page_size": page_size, "items": items}
    finally:
        con.close()


@app.get("/api/duplicates/near")
def near_duplicates(page: int = 1, page_size: int = 60, show_excluded: bool = False):
    """Paginated dHash near-duplicate candidates; by default only non-excluded pairs are shown."""
    page = max(1, page)
    page_size = min(100, max(1, page_size))
    con = db_connect()
    try:
        base_total = con.execute("""SELECT COUNT(*) FROM near_pairs p JOIN images a ON a.id=p.image_a JOIN images b ON b.id=p.image_b
            WHERE a.status!='quarantined' AND b.status!='quarantined'""").fetchone()[0]
        excluded_total = con.execute("""SELECT COUNT(*) FROM near_pairs p
            JOIN near_pair_exclusions e ON e.image_a=p.image_a AND e.image_b=p.image_b
            JOIN images a ON a.id=p.image_a JOIN images b ON b.id=p.image_b
            WHERE a.status!='quarantined' AND b.status!='quarantined'""").fetchone()[0]
        total = excluded_total if show_excluded else max(0, base_total - excluded_total)
        if show_excluded:
            review_join = "JOIN near_pair_exclusions e ON e.image_a=p.image_a AND e.image_b=p.image_b"
            review_filter = ""
        else:
            review_join = "LEFT JOIN near_pair_exclusions e ON e.image_a=p.image_a AND e.image_b=p.image_b"
            review_filter = "AND e.image_a IS NULL"
        rows = con.execute(f"""SELECT p.distance,a.*,b.id AS b_id,b.path AS b_path,b.name AS b_name,
            b.ext AS b_ext,b.size AS b_size,b.mtime AS b_mtime,b.width AS b_width,b.height AS b_height,
            b.exif_json AS b_exif_json,b.status AS b_status
            FROM near_pairs p JOIN images a ON a.id=p.image_a JOIN images b ON b.id=p.image_b
            {review_join} WHERE a.status!='quarantined' AND b.status!='quarantined' {review_filter}
            ORDER BY p.distance ASC,p.image_a,p.image_b LIMIT ? OFFSET ?""",
            (page_size, (page - 1) * page_size)).fetchall()
        items = []
        for r in rows:
            arow = {"id": r["id"], "name": r["name"], "path": r["path"], "ext": r["ext"],
                    "size": r["size"], "width": r["width"], "height": r["height"],
                    "exif": json.loads(r["exif_json"] or "{}"), "status": r["status"],
                    "thumb": f"/api/thumb/{r['id']}"}
            brow = {"id": r["b_id"], "name": r["b_name"], "path": r["b_path"], "ext": r["b_ext"],
                    "size": r["b_size"], "width": r["b_width"], "height": r["b_height"],
                    "exif": json.loads(r["b_exif_json"] or "{}"), "status": r["b_status"],
                    "thumb": f"/api/thumb/{r['b_id']}"}
            items.append({"distance": r["distance"], "a": arow, "b": brow,
                          "excluded": bool(show_excluded)})
        ready = get_app_state(con, "near_similarity_ready", "0") == "1"
        completed = get_app_state(con, "near_review_completed", "0") == "1"
        return {"total": total, "base_total": base_total, "excluded_total": excluded_total,
                "kept_total": max(0, base_total - excluded_total),
                "page": page, "page_size": page_size, "show_excluded": show_excluded,
                "similarity_ready": ready, "review_completed": completed, "items": items}
    finally:
        con.close()


@app.post("/api/duplicates/near/review")
def review_near_pairs(req: NearPairReviewRequest):
    """Persist only the false-positive pairs selected by the user; other pairs remain kept by default."""
    con = db_connect()
    excluded = restored = missing = 0
    now = time.time()
    try:
        with DB_LOCK:
            for item in req.items:
                image_a, image_b = sorted((int(item.image_a), int(item.image_b)))
                if image_a == image_b:
                    continue
                exists = con.execute("SELECT 1 FROM near_pairs WHERE image_a=? AND image_b=?",
                                     (image_a, image_b)).fetchone()
                if not exists:
                    missing += 1
                    continue
                if item.exclude:
                    cur = con.execute("""INSERT OR IGNORE INTO near_pair_exclusions(image_a,image_b,excluded_at)
                        VALUES(?,?,?)""", (image_a, image_b, now))
                    excluded += max(0, cur.rowcount)
                else:
                    cur = con.execute("DELETE FROM near_pair_exclusions WHERE image_a=? AND image_b=?",
                                      (image_a, image_b))
                    restored += max(0, cur.rowcount)
            if excluded or restored:
                set_app_state(con, "cleanup_prepared_pair_count", "0")
                con.execute("UPDATE duplicate_clusters SET status='stale' WHERE status IN ('pending','partial','conflict')")
            con.commit()
        return {"ok": True, "excluded": excluded, "restored": restored, "missing": missing}
    finally:
        con.close()


@app.post("/api/duplicates/near/complete")
def complete_near_review():
    if SCAN_STATE["running"] or HASH_STATE["running"] or SIMILARITY_STATE["running"]:
        raise HTTPException(409, "请等待扫描、指纹和近似图片分析任务结束")
    con = db_connect()
    try:
        if get_app_state(con, "near_similarity_ready", "0") != "1":
            raise HTTPException(409, "请先完成图片指纹计算和近似图片分析")
        if get_app_state(con, "near_similarity_truncated", "0") == "1":
            raise HTTPException(409, "本轮候选达到数量上限，只保存了部分结果；请调整阈值重新分析后再完成审核")
        set_app_state(con, "near_review_completed", "1")
        con.commit()
        base_total = con.execute("SELECT COUNT(*) FROM near_pairs").fetchone()[0]
        excluded_total = con.execute("SELECT COUNT(*) FROM near_pair_exclusions e JOIN near_pairs p ON p.image_a=e.image_a AND p.image_b=e.image_b").fetchone()[0]
        return {"ok": True, "completed": True, "kept": max(0, base_total - excluded_total),
                "excluded": excluded_total, "total": base_total}
    finally:
        con.close()


def _preprocess_visual_image(path: Path, torch_module):
    """Load an image and make a normalized 224x224 tensor without torchvision."""
    with Image.open(path) as source:
        source.seek(0)
        im = ImageOps.exif_transpose(source).convert("RGB")
        # Preserve the whole frame; pad to a square rather than cutting off outfit details.
        resampling = getattr(Image, "Resampling", Image).BICUBIC
        im = ImageOps.pad(im, (224, 224), method=resampling, color=(124, 116, 104), centering=(0.5, 0.5))
        raw = bytearray(im.tobytes())
    tensor = torch_module.frombuffer(raw, dtype=torch_module.uint8).reshape(224, 224, 3)
    tensor = tensor.permute(2, 0, 1).float().div_(255.0)
    mean = torch_module.tensor([0.485, 0.456, 0.406], dtype=torch_module.float32).view(3, 1, 1)
    std = torch_module.tensor([0.229, 0.224, 0.225], dtype=torch_module.float32).view(3, 1, 1)
    return (tensor - mean) / std


def _extract_model_vector(output, torch_module):
    if isinstance(output, dict):
        if "x_norm_clstoken" in output:
            output = output["x_norm_clstoken"]
        elif "x_norm_patchtokens" in output:
            output = output["x_norm_patchtokens"].mean(dim=1)
        else:
            raise RuntimeError("DINOv2 返回了无法识别的特征格式")
    elif isinstance(output, (tuple, list)):
        output = output[0]
    if output.ndim == 3:
        output = output[:, 0, :]
    elif output.ndim > 3:
        output = output.flatten(2).mean(dim=-1)
    if output.ndim != 2:
        raise RuntimeError(f"模型输出维度异常：{tuple(output.shape)}")
    return torch_module.nn.functional.normalize(output.float(), p=2, dim=1)


def _store_visual_batch(con, batch_rows, batch_tensors, model, device, torch_module):
    if not batch_rows:
        return 0
    images = torch_module.stack(batch_tensors).to(device)
    with torch_module.inference_mode():
        output = model(images)
        vectors = _extract_model_vector(output, torch_module).detach().cpu()
    now = time.time()
    stored = 0
    with DB_LOCK:
        for row, vec in zip(batch_rows, vectors):
            values = vec.tolist()
            blob = struct.pack("<" + "f" * len(values), *values)
            con.execute("""INSERT INTO visual_features(image_id,model,vector,feature_dim,file_size,file_mtime,status,created_at)
                VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(image_id) DO UPDATE SET
                model=excluded.model,vector=excluded.vector,feature_dim=excluded.feature_dim,
                file_size=excluded.file_size,file_mtime=excluded.file_mtime,status=excluded.status,created_at=excluded.created_at""",
                (row["id"], VISUAL_MODEL, sqlite3.Binary(blob), len(values), row["size"], row["mtime"], "ok", now))
            stored += 1
        con.commit()
    return stored


def _build_visual_pairs(con, torch_module, device):
    """Keep up to 8 nearest visual neighbors per image; never make groups automatically."""
    rows = con.execute("""SELECT f.image_id,f.vector,f.feature_dim FROM visual_features f
        JOIN images i ON i.id=f.image_id WHERE f.model=? AND f.vector IS NOT NULL AND f.status='ok'
        AND i.status!='quarantined' AND f.file_size=i.size AND f.file_mtime=i.mtime ORDER BY f.image_id""", (VISUAL_MODEL,)).fetchall()
    if len(rows) < 2:
        with DB_LOCK:
            con.execute("DELETE FROM visual_pairs WHERE model=?", (VISUAL_MODEL,))
            set_app_state(con, "visual_pairs_stale", "0")
            con.commit()
        return 0
    dim = int(rows[0]["feature_dim"])
    if any(int(r["feature_dim"]) != dim for r in rows):
        raise RuntimeError("视觉特征维度不一致，请重新计算视觉特征")
    ids = [int(r["image_id"]) for r in rows]
    # Metadata groups are soft candidate batches, not confirmed photo sets.
    memberships = defaultdict(set)
    group_members = defaultdict(list)
    id_to_index = {image_id: index for index, image_id in enumerate(ids)}
    for member in con.execute("SELECT sm.image_id,sm.session_id FROM metadata_session_members sm JOIN metadata_sessions ms ON ms.id=sm.session_id").fetchall():
        image_id = int(member["image_id"])
        session_id = int(member["session_id"])
        memberships[image_id].add(session_id)
        if image_id in id_to_index:
            group_members[session_id].append(id_to_index[image_id])
    vectors = []
    fmt = "<" + "f" * dim
    for row in rows:
        vectors.append(struct.unpack(fmt, row["vector"]))
    matrix = torch_module.tensor(vectors, dtype=torch_module.float32)
    matrix = torch_module.nn.functional.normalize(matrix, p=2, dim=1).to(device)
    n = len(ids)
    top_k = min(8, n - 1)
    # Within a shared metadata batch keep broad visual candidates. When metadata is absent,
    # use a stricter global fallback; across two different metadata batches keep only very
    # high visual matches so incorrect timestamps do not make us miss every cross-batch link.
    pair_scores = {}
    chunk_size = 256
    group_count = len(group_members)
    with VISUAL_LOCK:
        VISUAL_STATE.update({"stage": "matching", "processed": 0, "total": group_count + n,
                             "message": "视觉特征已提取，正在先按元数据批次检索，再进行缺失元数据补充检索"})
    # First perform an independent nearest-neighbour search inside every metadata group.
    # This avoids global top-k neighbours from another batch crowding out useful within-batch links.
    for group_index, (session_id, indices) in enumerate(group_members.items(), start=1):
        with VISUAL_LOCK:
            if VISUAL_STATE["stop"]:
                VISUAL_STATE["message"] = "视觉分析已停止（特征已保存，可继续分析）"
                return 0
        unique_indices = sorted(set(indices))
        if len(unique_indices) < 2:
            continue
        group_matrix = matrix[unique_indices]
        k = min(8, len(unique_indices) - 1)
        group_scores = group_matrix @ group_matrix.T
        group_scores.fill_diagonal_(-1.0)
        vals, inds = torch_module.topk(group_scores, k=k, dim=1)
        vals = vals.detach().cpu().tolist()
        inds = inds.detach().cpu().tolist()
        for local_idx, (score_list, index_list) in enumerate(zip(vals, inds)):
            image_id = ids[unique_indices[local_idx]]
            for score, other_local_idx in zip(score_list, index_list):
                score = float(score)
                if score < 0.50:
                    continue
                other_id = ids[unique_indices[int(other_local_idx)]]
                key = (min(image_id, other_id), max(image_id, other_id))
                if key not in pair_scores or score > pair_scores[key][0] or pair_scores[key][1] != "same_batch":
                    pair_scores[key] = (score, "same_batch", "两张图片共享至少一个元数据候选组；已在该组内部独立检索近邻")
        with VISUAL_LOCK:
            VISUAL_STATE["processed"] = group_index
            VISUAL_STATE["total"] = max(1, group_count + n)
            VISUAL_STATE["pairs"] = len(pair_scores)

    # Then run global top-k only as a fallback for missing metadata and very strong cross-batch links.
    for start in range(0, n, chunk_size):
        with VISUAL_LOCK:
            if VISUAL_STATE["stop"]:
                VISUAL_STATE["message"] = "视觉分析已停止（特征已保存，可继续分析）"
                return 0
        end = min(n, start + chunk_size)
        scores = matrix[start:end] @ matrix.T
        row_indices = torch_module.arange(start, end, device=device)
        scores[torch_module.arange(end - start, device=device), row_indices] = -1.0
        vals, inds = torch_module.topk(scores, k=top_k, dim=1)
        vals = vals.detach().cpu().tolist()
        inds = inds.detach().cpu().tolist()
        for local_idx, (score_list, index_list) in enumerate(zip(vals, inds)):
            image_id = ids[start + local_idx]
            for score, other_idx in zip(score_list, index_list):
                score = float(score)
                other_id = ids[int(other_idx)]
                groups_a = memberships.get(image_id, set())
                groups_b = memberships.get(other_id, set())
                if groups_a.intersection(groups_b):
                    continue  # handled by the independent within-group pass above
                if not groups_a or not groups_b:
                    metadata_scope = "metadata_missing"
                    metadata_reason = "至少一张图片缺少可用预分组线索，使用较严格的全库视觉补充检索"
                    candidate_floor = 0.78
                else:
                    metadata_scope = "cross_batch_high"
                    metadata_reason = "两张图片属于不同元数据候选批次，仅保留极高视觉相似度作为时间/元数据异常回查线索"
                    candidate_floor = 0.90
                if score < candidate_floor:
                    continue
                key = (min(image_id, other_id), max(image_id, other_id))
                if key not in pair_scores or score > pair_scores[key][0]:
                    pair_scores[key] = (score, metadata_scope, metadata_reason)
        with VISUAL_LOCK:
            VISUAL_STATE["processed"] = group_count + end
            VISUAL_STATE["total"] = max(1, group_count + n)
            VISUAL_STATE["pairs"] = len(pair_scores)
    now = time.time()
    with DB_LOCK:
        con.execute("DELETE FROM visual_pairs WHERE model=?", (VISUAL_MODEL,))
        con.executemany("INSERT OR REPLACE INTO visual_pairs(image_a,image_b,similarity,model,created_at,metadata_scope,metadata_reason) VALUES(?,?,?,?,?,?,?)",
                        [(a, b, score, VISUAL_MODEL, now, scope, reason)
                         for (a, b), (score, scope, reason) in pair_scores.items()])
        set_app_state(con, "visual_pairs_stale", "0")
        con.commit()
    return len(pair_scores)


def visual_worker(workspace: Path):
    con = None
    try:
        set_workspace(workspace)
        try:
            import torch
        except Exception as exc:
            raise RuntimeError("尚未安装 PyTorch。请先运行「安装视觉依赖.bat」，再重启程序。详情见 README。") from exc
        device = "cuda" if torch.cuda.is_available() else "cpu"
        with VISUAL_LOCK:
            VISUAL_STATE.update({"stage": "checking", "device": device, "message": "正在检查尚未提取特征的图片",
                                 "started": time.time(), "finished": None, "processed": 0, "total": 0, "errors": 0, "pairs": 0})
        con = db_connect()
        rows = con.execute("""SELECT i.id,i.path,i.size,i.mtime FROM images i
            LEFT JOIN visual_features f ON f.image_id=i.id AND f.model=?
            WHERE i.status!='quarantined' AND (f.image_id IS NULL OR f.vector IS NULL OR f.file_size!=i.size OR f.file_mtime!=i.mtime)
            ORDER BY i.id""", (VISUAL_MODEL,)).fetchall()
        model = None
        if rows:
            with VISUAL_LOCK:
                VISUAL_STATE.update({"stage": "loading", "message": "正在加载 DINOv2 模型；首次运行需要联网下载模型文件",
                                     "total": len(rows)})
            # Official DINOv2 pretrained ViT-S/14 backbone (21M parameters, 384-d features).
            # This is a fixed, trusted upstream repository. Skip Hub's GitHub API
            # branch-ownership validation: some PyTorch Hub versions raise
            # KeyError('Authorization') when the unauthenticated API request fails.
            model = torch.hub.load(
                "facebookresearch/dinov2",
                "dinov2_vits14",
                trust_repo=True,
                skip_validation=True,
            )
            model.eval().to(device)
        with VISUAL_LOCK:
            VISUAL_STATE.update({"stage": "extracting", "processed": 0, "total": len(rows),
                                 "message": "正在提取图片视觉特征" if rows else "所有保留图片已有视觉特征，直接复用缓存重新生成候选"})
        batch_rows, batch_tensors = [], []
        batch_size = 8 if device == "cuda" else 4
        processed = 0
        for row in rows:
            with VISUAL_LOCK:
                if VISUAL_STATE["stop"]:
                    VISUAL_STATE["message"] = "视觉特征计算已停止；已完成部分已保存，下次可续算"
                    break
                VISUAL_STATE["current"] = row["path"]
            try:
                path = Path(row["path"])
                st = path.stat()
                if st.st_size != row["size"] or st.st_mtime != row["mtime"]:
                    raise RuntimeError("文件与扫描记录不一致，请先重新扫描")
                tensor = _preprocess_visual_image(path, torch)
                batch_rows.append(row)
                batch_tensors.append(tensor)
            except Exception as exc:
                with DB_LOCK:
                    con.execute("""INSERT INTO visual_features(image_id,model,vector,feature_dim,file_size,file_mtime,status,created_at)
                        VALUES(?,?,NULL,0,?,?,?,?) ON CONFLICT(image_id) DO UPDATE SET
                        model=excluded.model,vector=NULL,feature_dim=0,file_size=excluded.file_size,
                        file_mtime=excluded.file_mtime,status=excluded.status,created_at=excluded.created_at""",
                        (row["id"], VISUAL_MODEL, row["size"], row["mtime"], f"读取失败：{str(exc)[:120]}", time.time()))
                    con.commit()
                with VISUAL_LOCK:
                    VISUAL_STATE["errors"] += 1
            if len(batch_rows) >= batch_size:
                try:
                    _store_visual_batch(con, batch_rows, batch_tensors, model, device, torch)
                except RuntimeError as exc:
                    if device == "cuda" and "out of memory" in str(exc).lower() and len(batch_rows) > 1:
                        torch.cuda.empty_cache()
                        # Retry this batch as single images to fit small VRAM devices.
                        for one_row, one_tensor in zip(batch_rows, batch_tensors):
                            _store_visual_batch(con, [one_row], [one_tensor], model, device, torch)
                    else:
                        raise
                processed += len(batch_rows)
                with VISUAL_LOCK:
                    VISUAL_STATE["processed"] = processed
                batch_rows, batch_tensors = [], []
        if batch_rows:
            try:
                _store_visual_batch(con, batch_rows, batch_tensors, model, device, torch)
                processed += len(batch_rows)
                with VISUAL_LOCK:
                    VISUAL_STATE["processed"] = processed
            except RuntimeError as exc:
                if device == "cuda" and "out of memory" in str(exc).lower():
                    torch.cuda.empty_cache()
                    for one_row, one_tensor in zip(batch_rows, batch_tensors):
                        _store_visual_batch(con, [one_row], [one_tensor], model, device, torch)
                    processed += len(batch_rows)
                    with VISUAL_LOCK:
                        VISUAL_STATE["processed"] = processed
                else:
                    raise
        with VISUAL_LOCK:
            stopped = VISUAL_STATE["stop"]
        if not stopped:
            count = _build_visual_pairs(con, torch, device)
            with VISUAL_LOCK:
                if VISUAL_STATE["stop"]:
                    VISUAL_STATE.update({"stage": "stopped", "pairs": count,
                        "message": f"视觉分析已停止；当前候选 {count} 对"})
                else:
                    VISUAL_STATE.update({"stage": "done", "pairs": count,
                        "message": f"视觉特征计算和候选检索完成，共生成 {count} 对候选"})
    except Exception as exc:
        with VISUAL_LOCK:
            VISUAL_STATE["message"] = f"视觉分析失败：{type(exc).__name__}: {exc}"
            VISUAL_STATE["stage"] = "error"
    finally:
        if con is not None:
            con.close()
        with VISUAL_LOCK:
            VISUAL_STATE["running"] = False
            VISUAL_STATE["finished"] = time.time()



@app.get("/api/metadata/status")
def metadata_status():
    with METADATA_LOCK:
        result = dict(METADATA_STATE)
    con = db_connect()
    try:
        report = _metadata_report(con)
        result.update(report)
    finally:
        con.close()
    return result


def _metadata_report(con: sqlite3.Connection) -> dict:
    active = con.execute("SELECT COUNT(*) FROM images WHERE status!='quarantined'").fetchone()[0]
    near_ready = get_app_state(con, "near_similarity_ready", "0") == "1"
    near_review_completed = get_app_state(con, "near_review_completed", "0") == "1"
    accepted_pairs = con.execute("""SELECT COUNT(*) FROM near_pairs p
        JOIN images a ON a.id=p.image_a JOIN images b ON b.id=p.image_b
        LEFT JOIN near_pair_exclusions e ON e.image_a=p.image_a AND e.image_b=p.image_b
        WHERE e.image_a IS NULL AND a.status!='quarantined' AND b.status!='quarantined'""").fetchone()[0]
    duplicate_cluster_count = con.execute("SELECT COUNT(*) FROM duplicate_clusters").fetchone()[0]
    pending_duplicate_groups = con.execute("SELECT COUNT(*) FROM duplicate_clusters WHERE status IN ('pending','partial')").fetchone()[0]
    conflict_duplicate_groups = con.execute("SELECT COUNT(*) FROM duplicate_clusters WHERE status='conflict'").fetchone()[0]
    prepared_pair_count = int(get_app_state(con, "cleanup_prepared_pair_count", "0") or 0)
    cleanup_current = accepted_pairs == 0 or prepared_pair_count == accepted_pairs
    can_start_metadata = (near_ready and near_review_completed and cleanup_current
                          and pending_duplicate_groups == 0)
    if not near_ready or not near_review_completed:
        metadata_start_reason = "请先完成第一阶段：dHash 近似图片审核。"
    elif accepted_pairs > 0 and not cleanup_current:
        metadata_start_reason = "重复配对或隔离状态已变化，请重新生成重复图片组并完成隔离。"
    elif pending_duplicate_groups > 0:
        metadata_start_reason = f"还有 {pending_duplicate_groups} 组重复图片未完成隔离。"
    else:
        metadata_start_reason = "可以开始元数据分析。"
    rows = con.execute("""SELECT COUNT(*) analyzed,
        SUM(CASE WHEN m.capture_epoch IS NOT NULL THEN 1 ELSE 0 END) with_capture_time,
        SUM(CASE WHEN m.has_exif=1 THEN 1 ELSE 0 END) with_exif,
        SUM(CASE WHEN m.has_xmp=1 THEN 1 ELSE 0 END) with_xmp,
        SUM(CASE WHEN m.has_iptc=1 THEN 1 ELSE 0 END) with_iptc,
        SUM(CASE WHEN m.camera_model!='' OR m.camera_make!='' THEN 1 ELSE 0 END) with_camera,
        SUM(CASE WHEN m.status='no_metadata' THEN 1 ELSE 0 END) no_metadata,
        SUM(CASE WHEN m.status='error' THEN 1 ELSE 0 END) errors
        FROM photo_metadata m JOIN images i ON i.id=m.image_id WHERE i.status!='quarantined'""").fetchone()
    state_ready = get_app_state(con, "metadata_ready", "0") == "1"
    groups_built = get_app_state(con, "metadata_sessions_built", "0") == "1"
    group_stats = con.execute("""SELECT kind,COUNT(*) n,COALESCE(SUM(member_count),0) memberships
        FROM metadata_sessions GROUP BY kind""").fetchall()
    return {"active_images": active, "analyzed": rows["analyzed"] or 0,
            "with_capture_time": rows["with_capture_time"] or 0, "with_exif": rows["with_exif"] or 0,
            "with_xmp": rows["with_xmp"] or 0, "with_iptc": rows["with_iptc"] or 0,
            "with_camera": rows["with_camera"] or 0, "no_metadata": rows["no_metadata"] or 0,
            "metadata_errors": rows["errors"] or 0, "metadata_ready": state_ready,
            "sessions_built": groups_built, "session_count": sum(r["n"] for r in group_stats),
            "session_types": {r["kind"]: {"groups": r["n"], "memberships": r["memberships"]} for r in group_stats},
            "near_similarity_ready": near_ready, "near_review_completed": near_review_completed,
            "accepted_dhash_pairs": accepted_pairs, "duplicate_cluster_count": duplicate_cluster_count,
            "cleanup_prepared_pair_count": prepared_pair_count, "cleanup_current": cleanup_current,
            "pending_duplicate_groups": pending_duplicate_groups,
            "conflict_duplicate_groups": conflict_duplicate_groups,
            "can_start_metadata": can_start_metadata, "metadata_start_reason": metadata_start_reason}


@app.post("/api/metadata/start")
def start_metadata_analysis():
    if SCAN_STATE["running"] or HASH_STATE["running"] or SIMILARITY_STATE["running"] or VISUAL_STATE["running"]:
        raise HTTPException(409, "请等待扫描、指纹、近似图片或视觉分析结束")
    # Keep the intended project order: first finish dHash review (and the
    # duplicate-cleanup stage), then inspect metadata, then run DINOv2 retrieval.
    con = db_connect()
    try:
        report = _metadata_report(con)
        if not report["can_start_metadata"]:
            raise HTTPException(409, report["metadata_start_reason"])
    finally:
        con.close()
    with METADATA_LOCK:
        if METADATA_STATE["running"]:
            raise HTTPException(409, "元数据分析已经在运行")
        METADATA_STATE.update({"running": True, "stop": False, "processed": 0, "total": 0,
                               "cached": 0, "errors": 0, "current": "", "started": time.time(),
                               "finished": None, "message": "正在启动元数据分析"})
    workspace = current_workspace()
    conflict_groups = 0
    try:
        check_con = db_connect()
        try:
            conflict_groups = check_con.execute("SELECT COUNT(*) FROM duplicate_clusters WHERE status='conflict'").fetchone()[0]
        finally:
            check_con.close()
    except Exception:
        conflict_groups = 0
    threading.Thread(target=metadata_worker, args=(workspace,), daemon=True).start()
    return {"ok": True, "message": "元数据分析已启动", "conflict_groups": conflict_groups}


@app.post("/api/metadata/stop")
def stop_metadata_analysis():
    with METADATA_LOCK:
        if METADATA_STATE["running"]:
            METADATA_STATE["stop"] = True
            METADATA_STATE["message"] = "正在停止元数据分析……"
    return {"ok": True}


@app.get("/api/metadata/report")
def metadata_report():
    con = db_connect()
    try:
        return _metadata_report(con)
    finally:
        con.close()


@app.post("/api/metadata/sessions/build")
def create_metadata_sessions(req: MetadataBuildRequest):
    if req.min_gap_minutes > req.max_gap_minutes:
        raise HTTPException(422, "最短相邻拍摄间隔不能大于最长相邻拍摄间隔")
    if (SCAN_STATE["running"] or HASH_STATE["running"] or SIMILARITY_STATE["running"]
            or VISUAL_STATE["running"] or METADATA_STATE["running"]):
        raise HTTPException(409, "请等待扫描、指纹、近似图片、元数据或视觉分析结束")
    con = db_connect()
    try:
        report = _metadata_report(con)
        if not report["metadata_ready"] or report["analyzed"] < report["active_images"]:
            raise HTTPException(409, "请先完成全部在库图片的元数据分析")
        built = build_metadata_groups(con, req.min_gap_minutes, req.max_gap_minutes)
        return {"ok": True, **built, "min_gap_minutes": req.min_gap_minutes, "max_gap_minutes": req.max_gap_minutes}
    finally:
        con.close()


@app.get("/api/metadata/sessions")
def metadata_sessions(page: int = 1, page_size: int = 20, kind: str = "all"):
    page = max(1, page)
    page_size = min(60, max(1, page_size))
    con = db_connect()
    try:
        where = "WHERE 1=1"
        args = []
        if kind != "all":
            where += " AND kind=?"
            args.append(kind)
        total = con.execute(f"SELECT COUNT(*) FROM metadata_sessions {where}", args).fetchone()[0]
        rows = con.execute(f"SELECT * FROM metadata_sessions {where} ORDER BY score DESC,member_count DESC,id LIMIT ? OFFSET ?",
                           args + [page_size, (page - 1) * page_size]).fetchall()
        items = []
        for row in rows:
            member_rows = con.execute("""SELECT i.* FROM metadata_session_members sm JOIN images i ON i.id=sm.image_id
                WHERE sm.session_id=? AND i.status!='quarantined' ORDER BY i.id LIMIT 8""", (row["id"],)).fetchall()
            items.append({"id": row["id"], "kind": row["kind"], "label": row["label"],
                          "start_time": row["start_time"], "end_time": row["end_time"],
                          "member_count": row["member_count"], "confidence": row["confidence"],
                          "score": row["score"], "reasons": json.loads(row["reasons_json"] or "[]"),
                          "members": [image_to_dict(x) for x in member_rows]})
        return {"total": total, "page": page, "page_size": page_size, "kind": kind, "items": items}
    finally:
        con.close()


@app.get("/api/metadata/sessions/{session_id}/images")
def metadata_session_images(session_id: int, page: int = 1, page_size: int = 60):
    page = max(1, page)
    page_size = min(300, max(1, page_size))
    con = db_connect()
    try:
        session = con.execute("SELECT * FROM metadata_sessions WHERE id=?", (session_id,)).fetchone()
        if not session:
            raise HTTPException(404, "元数据候选组不存在")
        total = con.execute("""SELECT COUNT(*) FROM metadata_session_members sm JOIN images i ON i.id=sm.image_id
            WHERE sm.session_id=? AND i.status!='quarantined'""", (session_id,)).fetchone()[0]
        rows = con.execute("""SELECT i.* FROM metadata_session_members sm JOIN images i ON i.id=sm.image_id
            WHERE sm.session_id=? AND i.status!='quarantined' ORDER BY i.id LIMIT ? OFFSET ?""",
            (session_id, page_size, (page - 1) * page_size)).fetchall()
        return {"session_id": session_id, "label": session["label"], "total": total, "page": page,
                "page_size": page_size, "items": [image_to_dict(r) for r in rows]}
    finally:
        con.close()


def _candidate_kind_label(kind: str) -> str:
    return {
        "time_batch": "拍摄时间批次（主要依据）",
        "shared_title": "共同标题（辅助依据）",
        "shared_keyword": "共同关键词（弱辅助依据）",
        "folder_hint": "同一子目录（弱辅助依据）",
        "manual_split": "人工拆分",
        "manual_merge": "人工合并",
    }.get(kind, kind)


def _candidate_summary(con: sqlite3.Connection, row: sqlite3.Row, preview_count: int = 6) -> dict:
    members = con.execute("""SELECT i.* FROM photo_set_candidate_members cm
        JOIN images i ON i.id=cm.image_id
        LEFT JOIN photo_metadata m ON m.image_id=i.id
        WHERE cm.candidate_id=? AND i.status!='quarantined'
        ORDER BY COALESCE(m.capture_epoch, i.mtime), i.id LIMIT ?""", (row["id"], preview_count)).fetchall()
    try:
        reasons = json.loads(row["source_reasons_json"] or "[]")
    except Exception:
        reasons = []
    actual_count = con.execute("""SELECT COUNT(*) FROM photo_set_candidate_members cm
        JOIN images i ON i.id=cm.image_id WHERE cm.candidate_id=? AND i.status!='quarantined'""",
        (row["id"],)).fetchone()[0]
    visual_stats = con.execute("""SELECT COUNT(*) AS pair_count,AVG(p.similarity) AS avg_similarity
        FROM visual_pairs p
        JOIN photo_set_candidate_members a ON a.candidate_id=? AND a.image_id=p.image_a
        JOIN photo_set_candidate_members b ON b.candidate_id=? AND b.image_id=p.image_b
        WHERE p.model=? AND NOT EXISTS (
            SELECT 1 FROM visual_pair_exclusions e
            WHERE e.image_a=p.image_a AND e.image_b=p.image_b AND e.model=p.model
        )""", (row["id"], row["id"], VISUAL_MODEL)).fetchone()
    visual_stale = get_app_state(con, "visual_pairs_stale", "0") == "1"
    return {
        "id": row["id"], "parent_id": row["parent_id"], "name": row["name"],
        "source_session_id": row["source_session_id"], "source_kind": row["source_kind"],
        "source_kind_label": _candidate_kind_label(row["source_kind"]),
        "source_label": row["source_label"], "confidence": row["confidence"],
        "score": row["score"], "status": row["status"], "member_count": actual_count,
        "confirmed_group_id": row["confirmed_group_id"], "reasons": reasons,
        "preview": [image_to_dict(x) for x in members],
        "visual_pair_count": 0 if visual_stale else int(visual_stats["pair_count"] or 0),
        "visual_avg_similarity": None if visual_stale or visual_stats["avg_similarity"] is None else float(visual_stats["avg_similarity"]),
        "visual_stats_stale": visual_stale,
        "created_at": row["created_at"], "updated_at": row["updated_at"]
    }


def _candidate_snapshot(con: sqlite3.Connection, candidate_id: int) -> dict:
    row = con.execute("SELECT * FROM photo_set_candidates WHERE id=?", (candidate_id,)).fetchone()
    if not row:
        raise HTTPException(404, f"候选组 #{candidate_id} 不存在")
    return {
        "row": {key: row[key] for key in row.keys()},
        "members": [int(r[0]) for r in con.execute(
            "SELECT image_id FROM photo_set_candidate_members WHERE candidate_id=? ORDER BY image_id",
            (candidate_id,)).fetchall()],
    }


def _restore_candidate_snapshot(con: sqlite3.Connection, snapshot: dict) -> None:
    row = snapshot["row"]
    candidate_id = int(row["id"])
    columns = [k for k in row.keys() if k != "id"]
    con.execute("DELETE FROM photo_set_candidate_members WHERE candidate_id=?", (candidate_id,))
    con.execute(
        "UPDATE photo_set_candidates SET " + ",".join(f"{c}=?" for c in columns) + " WHERE id=?",
        [row[c] for c in columns] + [candidate_id],
    )
    now = time.time()
    con.executemany(
        "INSERT INTO photo_set_candidate_members(candidate_id,image_id,added_at) VALUES(?,?,?)",
        [(candidate_id, int(image_id), now) for image_id in snapshot["members"]],
    )


@app.post("/api/photo-set-candidates/generate")
def generate_photo_set_candidates():
    if (SCAN_STATE["running"] or HASH_STATE["running"] or SIMILARITY_STATE["running"]
            or VISUAL_STATE["running"] or METADATA_STATE["running"]):
        raise HTTPException(409, "请等待扫描、指纹、元数据或视觉分析结束")
    con = db_connect()
    try:
        if get_app_state(con, "metadata_ready", "0") != "1" or get_app_state(con, "metadata_sessions_built", "0") != "1":
            raise HTTPException(409, "请先完成元数据分析并生成拍摄批次候选")

        existing_source_keys = {str(r[0]) for r in con.execute(
            "SELECT source_session_key FROM photo_set_candidates WHERE source_session_key!=''").fetchall()}
        assigned = {int(r[0]) for r in con.execute("""SELECT DISTINCT image_id FROM photo_group_members
            UNION SELECT DISTINCT image_id FROM photo_set_candidate_members""").fetchall()}
        sessions = con.execute("SELECT * FROM metadata_sessions ORDER BY score DESC,member_count DESC,id").fetchall()
        priority = {"time_batch": 0, "shared_title": 1, "shared_keyword": 2, "folder_hint": 3}
        sessions = sorted(sessions, key=lambda r: (priority.get(r["kind"], 9), -float(r["score"]), -int(r["member_count"]), int(r["id"])))
        created = {"time_batch": 0, "shared_title": 0, "shared_keyword": 0, "folder_hint": 0}
        total_members = 0
        now = time.time()
        with DB_LOCK:
            for session in sessions:
                sid = int(session["id"])
                session_key = str(session["session_key"])
                if session_key in existing_source_keys:
                    continue
                member_rows = con.execute("""SELECT i.id FROM metadata_session_members sm
                    JOIN images i ON i.id=sm.image_id WHERE sm.session_id=? AND i.status!='quarantined'
                    ORDER BY i.id""", (sid,)).fetchall()
                available = [int(r["id"]) for r in member_rows if int(r["id"]) not in assigned]
                if len(available) < 2:
                    continue
                # Keep memberships disjoint. More reliable capture-time batches get first claim;
                # title/keyword/folder hints only fill images not already assigned to a stronger group.
                cur = con.execute("""INSERT INTO photo_set_candidates(parent_id,source_session_id,source_session_key,source_kind,
                    source_label,source_reasons_json,source_start_time,source_end_time,name,confidence,score,status,member_count,created_at,updated_at)
                    VALUES(NULL,?,?,?,?,?,?,?,?,?,?,'pending',?,?,?)""",
                    (sid, session_key, session["kind"], session["label"], session["reasons_json"],
                     session["start_time"], session["end_time"], session["label"], session["confidence"],
                     float(session["score"]), len(available), now, now))
                candidate_id = cur.lastrowid
                con.executemany("INSERT INTO photo_set_candidate_members(candidate_id,image_id,added_at) VALUES(?,?,?)",
                                [(candidate_id, image_id, now) for image_id in available])
                assigned.update(available)
                created[session["kind"]] = created.get(session["kind"], 0) + 1
                total_members += len(available)
            con.commit()
        active_count = con.execute("SELECT COUNT(*) FROM images WHERE status!='quarantined'").fetchone()[0]
        grouped_count = con.execute("""SELECT COUNT(DISTINCT image_id) FROM (
            SELECT gm.image_id FROM photo_group_members gm JOIN images i ON i.id=gm.image_id WHERE i.status!='quarantined'
            UNION SELECT cm.image_id FROM photo_set_candidate_members cm
              JOIN photo_set_candidates c ON c.id=cm.candidate_id
              JOIN images i ON i.id=cm.image_id
              WHERE c.status IN ('pending','confirmed','skipped') AND i.status!='quarantined'
        )""").fetchone()[0]
        pending_count = con.execute("SELECT COUNT(*) FROM photo_set_candidates WHERE status='pending'").fetchone()[0]
        return {"ok": True, "created": created, "created_groups": sum(created.values()),
                "members_added": total_members, "pending_groups": pending_count,
                "assigned_images": grouped_count, "unassigned_images": max(0, active_count - grouped_count),
                "message": "已按可靠性从高到低生成不重叠的套图候选；同一图片不会同时进入两个待审核候选组。"}
    finally:
        con.close()


@app.get("/api/photo-set-candidates")
def list_photo_set_candidates(page: int = 1, page_size: int = 12, status: str = "pending"):
    page = max(1, page)
    page_size = min(30, max(1, page_size))
    con = db_connect()
    try:
        allowed = {"pending", "small", "large", "confirmed", "rejected", "skipped", "merged", "undone", "all"}
        if status not in allowed:
            raise HTTPException(400, "无效的候选状态")
        if status == "all":
            where, args = "", []
            order = "CASE status WHEN 'pending' THEN 0 WHEN 'skipped' THEN 1 WHEN 'confirmed' THEN 2 ELSE 3 END,score DESC,member_count DESC,id"
        elif status == "small":
            # Count live members instead of trusting the cached member_count column.
            where = """WHERE status='pending' AND (
                SELECT COUNT(*) FROM photo_set_candidate_members cm
                JOIN images i ON i.id=cm.image_id
                WHERE cm.candidate_id=photo_set_candidates.id AND i.status!='quarantined'
            ) BETWEEN 1 AND 5"""
            args = []
            order = "(SELECT COUNT(*) FROM photo_set_candidate_members cm JOIN images i ON i.id=cm.image_id WHERE cm.candidate_id=photo_set_candidates.id AND i.status!='quarantined') ASC,score DESC,id"
        elif status == "large":
            # More than five live members; calculate from membership rows to avoid stale cached counts.
            where = """WHERE status='pending' AND (
                SELECT COUNT(*) FROM photo_set_candidate_members cm
                JOIN images i ON i.id=cm.image_id
                WHERE cm.candidate_id=photo_set_candidates.id AND i.status!='quarantined'
            ) > 5"""
            args = []
            order = "(SELECT COUNT(*) FROM photo_set_candidate_members cm JOIN images i ON i.id=cm.image_id WHERE cm.candidate_id=photo_set_candidates.id AND i.status!='quarantined') DESC,score DESC,id"
        else:
            where, args = "WHERE status=?", [status]
            order = "score DESC,member_count DESC,id"
        total = con.execute(f"SELECT COUNT(*) FROM photo_set_candidates {where}", args).fetchone()[0]
        rows = con.execute(f"SELECT * FROM photo_set_candidates {where} ORDER BY {order} LIMIT ? OFFSET ?",
                            args + [page_size, (page - 1) * page_size]).fetchall()
        counts = {r["status"]: r["n"] for r in con.execute("SELECT status,COUNT(*) n FROM photo_set_candidates GROUP BY status").fetchall()}
        counts["pending_small"] = con.execute("""SELECT COUNT(*) FROM photo_set_candidates c WHERE c.status='pending' AND (
            SELECT COUNT(*) FROM photo_set_candidate_members cm JOIN images i ON i.id=cm.image_id
            WHERE cm.candidate_id=c.id AND i.status!='quarantined'
        ) BETWEEN 1 AND 5""").fetchone()[0]
        counts["pending_large"] = con.execute("""SELECT COUNT(*) FROM photo_set_candidates c WHERE c.status='pending' AND (
            SELECT COUNT(*) FROM photo_set_candidate_members cm JOIN images i ON i.id=cm.image_id
            WHERE cm.candidate_id=c.id AND i.status!='quarantined'
        ) > 5""").fetchone()[0]
        return {"total": total, "page": page, "page_size": page_size, "status": status,
                "counts": counts, "items": [_candidate_summary(con, r) for r in rows]}
    finally:
        con.close()


@app.get("/api/photo-set-candidates/{candidate_id}")
def get_photo_set_candidate(candidate_id: int, page: int = 1, page_size: int = 60):
    page = max(1, page)
    page_size = min(120, max(1, page_size))
    con = db_connect()
    try:
        candidate = con.execute("SELECT * FROM photo_set_candidates WHERE id=?", (candidate_id,)).fetchone()
        if not candidate:
            raise HTTPException(404, "套图候选不存在")
        total = con.execute("""SELECT COUNT(*) FROM photo_set_candidate_members cm JOIN images i ON i.id=cm.image_id
            WHERE cm.candidate_id=? AND i.status!='quarantined'""", (candidate_id,)).fetchone()[0]
        rows = con.execute("""SELECT i.*,m.capture_time,m.camera_model,m.lens_model,m.title,m.source_folder
            FROM photo_set_candidate_members cm JOIN images i ON i.id=cm.image_id
            LEFT JOIN photo_metadata m ON m.image_id=i.id
            WHERE cm.candidate_id=? AND i.status!='quarantined'
            ORDER BY COALESCE(m.capture_epoch,i.mtime),i.id LIMIT ? OFFSET ?""",
            (candidate_id, page_size, (page - 1) * page_size)).fetchall()
        visual_by_image = {}
        visual_stale = get_app_state(con, "visual_pairs_stale", "0") == "1"
        if rows and not visual_stale:
            stats_rows = con.execute("""SELECT image_id,COUNT(*) AS degree,AVG(similarity) AS avg_similarity FROM (
                SELECT p.image_a AS image_id,p.image_b AS other_id,p.similarity FROM visual_pairs p
                JOIN photo_set_candidate_members a ON a.candidate_id=? AND a.image_id=p.image_a
                JOIN photo_set_candidate_members b ON b.candidate_id=? AND b.image_id=p.image_b
                WHERE p.model=? AND NOT EXISTS (SELECT 1 FROM visual_pair_exclusions e WHERE e.image_a=p.image_a AND e.image_b=p.image_b AND e.model=p.model)
                UNION ALL
                SELECT p.image_b AS image_id,p.image_a AS other_id,p.similarity FROM visual_pairs p
                JOIN photo_set_candidate_members a ON a.candidate_id=? AND a.image_id=p.image_a
                JOIN photo_set_candidate_members b ON b.candidate_id=? AND b.image_id=p.image_b
                WHERE p.model=? AND NOT EXISTS (SELECT 1 FROM visual_pair_exclusions e WHERE e.image_a=p.image_a AND e.image_b=p.image_b AND e.model=p.model)
            ) GROUP BY image_id""", (candidate_id,candidate_id,VISUAL_MODEL,candidate_id,candidate_id,VISUAL_MODEL)).fetchall()
            visual_by_image = {int(r["image_id"]): {"visual_degree": int(r["degree"] or 0),
                "visual_avg_similarity": float(r["avg_similarity"]) if r["avg_similarity"] is not None else None}
                for r in stats_rows}
        items = []
        for row in rows:
            item = image_to_dict(row)
            item.update({"capture_time": row["capture_time"] or "", "camera_model": row["camera_model"] or "",
                         "lens_model": row["lens_model"] or "", "title": row["title"] or "",
                         "source_folder": row["source_folder"] or "", "visual_stats_stale": visual_stale,
                         **visual_by_image.get(int(row["id"]), {"visual_degree": 0, "visual_avg_similarity": None})})
            items.append(item)
        return {"candidate": _candidate_summary(con, candidate, preview_count=0), "total": total,
                "page": page, "page_size": page_size, "items": items}
    finally:
        con.close()


@app.post("/api/photo-set-candidates/{candidate_id}/split")
def split_photo_set_candidate(candidate_id: int, req: CandidateSplitRequest):
    chosen = sorted(set(req.image_ids))
    if not chosen:
        raise HTTPException(400, "请至少选择一张需要拆出的图片")
    con = db_connect()
    try:
        candidate = con.execute("SELECT * FROM photo_set_candidates WHERE id=?", (candidate_id,)).fetchone()
        if not candidate or candidate["status"] != "pending":
            raise HTTPException(404, "待审核套图候选不存在或已处理")
        current = {int(r[0]) for r in con.execute("SELECT image_id FROM photo_set_candidate_members WHERE candidate_id=?", (candidate_id,)).fetchall()}
        if not set(chosen).issubset(current):
            raise HTTPException(400, "选择的图片不属于当前候选组，请刷新后重试")
        if len(chosen) >= len(current):
            raise HTTPException(400, "不能把整组全部拆出；如果整组是一套写真，请直接确认整组")
        name = (req.name or f"{candidate['name']}（拆分组）").strip()[:120]
        if not name:
            name = f"{candidate['name']}（拆分组）"
        now = time.time()
        with DB_LOCK:
            parent_before = _candidate_snapshot(con, candidate_id)
            cur = con.execute("""INSERT INTO photo_set_candidates(parent_id,source_session_id,source_session_key,source_kind,
                source_label,source_reasons_json,source_start_time,source_end_time,name,confidence,score,status,member_count,created_at,updated_at)
                VALUES(?,NULL,'','manual_split',?,'[]','','',?,'人工拆分',1.0,'pending',?,?,?)""",
                (candidate_id, f"从候选组「{candidate['name']}」人工拆出", name, len(chosen), now, now))
            child_id = cur.lastrowid
            con.executemany("INSERT INTO photo_set_candidate_members(candidate_id,image_id,added_at) VALUES(?,?,?)",
                            [(child_id, image_id, now) for image_id in chosen])
            con.executemany("DELETE FROM photo_set_candidate_members WHERE candidate_id=? AND image_id=?",
                            [(candidate_id, image_id) for image_id in chosen])
            remaining = len(current) - len(chosen)
            con.execute("UPDATE photo_set_candidates SET member_count=?,updated_at=? WHERE id=?", (remaining, now, candidate_id))
            parent_after = con.execute("SELECT updated_at FROM photo_set_candidates WHERE id=?", (candidate_id,)).fetchone()[0]
            child_after = con.execute("SELECT updated_at FROM photo_set_candidates WHERE id=?", (child_id,)).fetchone()[0]
            payload = {"parent_before": parent_before, "child_id": int(child_id),
                       "expected_parent_updated_at": parent_after, "expected_child_updated_at": child_after}
            con.execute("INSERT INTO photo_set_candidate_history(action,payload_json,created_at) VALUES('split',?,?)",
                        (json.dumps(payload, ensure_ascii=False), now))
            con.commit()
        return {"ok": True, "child_id": child_id, "split_count": len(chosen), "remaining_count": remaining,
                "name": name, "message": "已拆分为独立套图候选；未移动或修改原始图片。可以在最近操作中撤销。"}
    finally:
        con.close()


@app.post("/api/photo-set-candidates/merge")
def merge_photo_set_candidates(req: CandidateMergeRequest):
    candidate_ids = list(dict.fromkeys(int(x) for x in req.candidate_ids))
    if len(candidate_ids) < 2:
        raise HTTPException(400, "至少选择两个候选组才能合并")
    if req.target_id is not None and int(req.target_id) not in candidate_ids:
        raise HTTPException(400, "主候选组必须来自本次选择的候选组")
    con = db_connect()
    try:
        rows = {}
        members = {}
        for candidate_id in candidate_ids:
            row = con.execute("SELECT * FROM photo_set_candidates WHERE id=?", (candidate_id,)).fetchone()
            if not row:
                raise HTTPException(404, f"候选组 #{candidate_id} 不存在")
            if row["status"] != "pending":
                raise HTTPException(409, f"候选组「{row['name']}」不是待审核状态，请先恢复或处理该组")
            rows[candidate_id] = row
            members[candidate_id] = [int(r[0]) for r in con.execute(
                "SELECT image_id FROM photo_set_candidate_members WHERE candidate_id=? ORDER BY image_id",
                (candidate_id,)).fetchall()]
        target_id = int(req.target_id) if req.target_id is not None else max(candidate_ids, key=lambda x: (len(members[x]), -candidate_ids.index(x)))
        target_row = rows[target_id]
        union_members = sorted({image_id for ids in members.values() for image_id in ids})
        if len(union_members) < 2:
            raise HTTPException(400, "合并后的候选组不足两张图片")
        if not union_members:
            raise HTTPException(400, "所选候选组没有图片")
        placeholders = ",".join("?" for _ in union_members)
        quarantined = con.execute(f"SELECT COUNT(*) FROM images WHERE id IN ({placeholders}) AND status='quarantined'", union_members).fetchone()[0]
        if quarantined:
            raise HTTPException(409, "所选候选组包含已隔离图片，请刷新候选列表后重试")
        confirmed_overlap = con.execute(f"SELECT COUNT(*) FROM photo_group_members WHERE image_id IN ({placeholders})", union_members).fetchone()[0]
        if confirmed_overlap:
            raise HTTPException(409, "部分图片已进入人工确认套图组，不能直接合并待审核候选")
        snapshots = [_candidate_snapshot(con, candidate_id) for candidate_id in candidate_ids]
        now = time.time()
        new_name = (req.name or target_row["name"]).strip()[:120]
        if not new_name:
            raise HTTPException(400, "合并后的候选组名称不能为空")
        source_names = [str(rows[x]["name"]) for x in candidate_ids if x != target_id]
        with DB_LOCK:
            existing_target = set(members[target_id])
            add_ids = [x for x in union_members if x not in existing_target]
            con.executemany("INSERT INTO photo_set_candidate_members(candidate_id,image_id,added_at) VALUES(?,?,?)",
                            [(target_id, image_id, now) for image_id in add_ids])
            for source_id in candidate_ids:
                if source_id == target_id:
                    continue
                con.execute("DELETE FROM photo_set_candidate_members WHERE candidate_id=?", (source_id,))
                con.execute("UPDATE photo_set_candidates SET status='merged',member_count=0,updated_at=? WHERE id=?",
                            (now, source_id))
            label = f"手动合并候选组：{', '.join('#'+str(x) for x in candidate_ids)}"
            reasons = [f"由 {len(candidate_ids)} 个候选组人工合并", f"主组 #{target_id}"]
            con.execute("""UPDATE photo_set_candidates SET name=?,source_kind='manual_merge',source_label=?,
                source_reasons_json=?,member_count=?,updated_at=? WHERE id=?""",
                (new_name, label, json.dumps(reasons, ensure_ascii=False), len(union_members), now, target_id))
            payload = {"candidate_snapshots": snapshots, "target_id": target_id,
                       "expected_target_updated_at": now, "merged_ids": candidate_ids}
            con.execute("INSERT INTO photo_set_candidate_history(action,payload_json,created_at) VALUES('merge',?,?)",
                        (json.dumps(payload, ensure_ascii=False), now))
            con.commit()
        return {"ok": True, "target_id": target_id, "merged_ids": candidate_ids,
                "merged_group_count": len(candidate_ids), "member_count": len(union_members),
                "duplicate_members_removed": sum(len(v) for v in members.values()) - len(union_members),
                "name": new_name, "message": "候选组合并完成；原始图片没有移动或修改。可在最近操作中撤销。"}
    finally:
        con.close()


@app.get("/api/photo-set-candidate-merge-suggestions")
def photo_set_candidate_merge_suggestions(limit: int = 40, min_similarity: float = 0.80):
    limit = min(100, max(1, limit))
    min_similarity = min(0.99, max(0.50, float(min_similarity)))
    con = db_connect()
    try:
        if get_app_state(con, "visual_pairs_stale", "0") == "1":
            return {"items": [], "stale": True, "message": "视觉候选已过期，请先重新生成视觉候选。"}
        rows = con.execute("""
            SELECT
                CASE WHEN ca.id<cb.id THEN ca.id ELSE cb.id END AS candidate_a,
                CASE WHEN ca.id<cb.id THEN cb.id ELSE ca.id END AS candidate_b,
                COUNT(*) AS cross_pair_count,
                AVG(p.similarity) AS avg_similarity,
                MAX(p.similarity) AS max_similarity
            FROM visual_pairs p
            JOIN photo_set_candidate_members ma ON ma.image_id=p.image_a
            JOIN photo_set_candidates ca ON ca.id=ma.candidate_id AND ca.status='pending'
            JOIN photo_set_candidate_members mb ON mb.image_id=p.image_b
            JOIN photo_set_candidates cb ON cb.id=mb.candidate_id AND cb.status='pending' AND cb.id!=ca.id
            JOIN images ia ON ia.id=p.image_a AND ia.status!='quarantined'
            JOIN images ib ON ib.id=p.image_b AND ib.status!='quarantined'
            WHERE p.model=? AND p.similarity>=?
              AND NOT EXISTS (SELECT 1 FROM visual_pair_exclusions e
                WHERE e.image_a=p.image_a AND e.image_b=p.image_b AND e.model=p.model)
            GROUP BY candidate_a,candidate_b
            HAVING COUNT(*)>=2 OR MAX(p.similarity)>=0.92
            ORDER BY cross_pair_count DESC,max_similarity DESC,avg_similarity DESC
            LIMIT ?
        """, (VISUAL_MODEL, min_similarity, limit)).fetchall()
        items = []
        for row in rows:
            candidate_a_id = int(row["candidate_a"])
            candidate_b_id = int(row["candidate_b"])
            a = con.execute("SELECT * FROM photo_set_candidates WHERE id=?", (candidate_a_id,)).fetchone()
            b = con.execute("SELECT * FROM photo_set_candidates WHERE id=?", (candidate_b_id,)).fetchone()
            # Return actual cross-group image matches, not just text counters. This lets
            # the reviewer inspect why the two candidate groups were linked.
            matched_rows = con.execute("""
                SELECT
                    CASE WHEN ca.id=? THEN p.image_a ELSE p.image_b END AS candidate_a_image_id,
                    CASE WHEN ca.id=? THEN p.image_b ELSE p.image_a END AS candidate_b_image_id,
                    p.similarity
                FROM visual_pairs p
                JOIN photo_set_candidate_members ma ON ma.image_id=p.image_a
                JOIN photo_set_candidates ca ON ca.id=ma.candidate_id AND ca.status='pending'
                JOIN photo_set_candidate_members mb ON mb.image_id=p.image_b
                JOIN photo_set_candidates cb ON cb.id=mb.candidate_id AND cb.status='pending' AND cb.id!=ca.id
                JOIN images ia ON ia.id=p.image_a AND ia.status!='quarantined'
                JOIN images ib ON ib.id=p.image_b AND ib.status!='quarantined'
                WHERE ((ca.id=? AND cb.id=?) OR (ca.id=? AND cb.id=?))
                  AND p.model=? AND p.similarity>=?
                  AND NOT EXISTS (SELECT 1 FROM visual_pair_exclusions e
                    WHERE e.image_a=p.image_a AND e.image_b=p.image_b AND e.model=p.model)
                ORDER BY p.similarity DESC
                LIMIT 6
            """, (candidate_a_id, candidate_a_id, candidate_a_id, candidate_b_id,
                  candidate_b_id, candidate_a_id, VISUAL_MODEL, min_similarity)).fetchall()
            image_ids = sorted({int(p["candidate_a_image_id"]) for p in matched_rows} |
                                {int(p["candidate_b_image_id"]) for p in matched_rows})
            image_map = {}
            if image_ids:
                placeholders = ",".join("?" for _ in image_ids)
                image_map = {int(ir["id"]): image_to_dict(ir) for ir in con.execute(
                    f"SELECT * FROM images WHERE id IN ({placeholders})", image_ids).fetchall()}
            cross_pairs = [{
                "a": image_map[int(p["candidate_a_image_id"])],
                "b": image_map[int(p["candidate_b_image_id"])],
                "similarity": float(p["similarity"]),
            } for p in matched_rows if int(p["candidate_a_image_id"]) in image_map and int(p["candidate_b_image_id"]) in image_map]
            items.append({
                "candidate_a": _candidate_summary(con, a, preview_count=3),
                "candidate_b": _candidate_summary(con, b, preview_count=3),
                "cross_pairs": cross_pairs,
                "cross_pair_count": int(row["cross_pair_count"]),
                "avg_similarity": float(row["avg_similarity"] or 0),
                "max_similarity": float(row["max_similarity"] or 0),
                "reason": "两个候选组之间存在多对视觉近邻" if int(row["cross_pair_count"]) >= 2 else "存在一对极高视觉相似图片，建议人工核对",
            })
        return {"items": items, "stale": False, "min_similarity": min_similarity,
                "message": "跨组视觉关联只用于提示，不代表两组一定属于同一套写真。"}
    finally:
        con.close()


@app.get("/api/photo-set-candidate-history")
def photo_set_candidate_history(limit: int = 10):
    limit = min(30, max(1, limit))
    con = db_connect()
    try:
        rows = con.execute("SELECT * FROM photo_set_candidate_history ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        items = []
        for row in rows:
            payload = json.loads(row["payload_json"] or "{}")
            undo_possible = row["undone_at"] is None
            reason = "可撤销"
            if undo_possible and row["action"] == "merge":
                target = con.execute("SELECT status,updated_at FROM photo_set_candidates WHERE id=?", (payload["target_id"],)).fetchone()
                if not target or target["status"] != "pending" or abs(float(target["updated_at"])-float(payload["expected_target_updated_at"]))>1e-6:
                    undo_possible = False; reason = "相关候选组已被后续操作修改，不能安全撤销"
                else:
                    for cid in payload["merged_ids"]:
                        if cid == payload["target_id"]: continue
                        src = con.execute("SELECT status FROM photo_set_candidates WHERE id=?", (cid,)).fetchone()
                        if not src or src["status"] != "merged":
                            undo_possible = False; reason = "被合并的来源组已被后续操作修改，不能安全撤销"; break
            elif undo_possible and row["action"] == "split":
                parent = payload["parent_before"]["row"]
                parent_now = con.execute("SELECT status,updated_at FROM photo_set_candidates WHERE id=?", (parent["id"],)).fetchone()
                child_now = con.execute("SELECT status,updated_at FROM photo_set_candidates WHERE id=?", (payload["child_id"],)).fetchone()
                if (not parent_now or parent_now["status"] != "pending" or
                    abs(float(parent_now["updated_at"])-float(payload["expected_parent_updated_at"]))>1e-6 or
                    not child_now or child_now["status"] != "pending" or
                    abs(float(child_now["updated_at"])-float(payload["expected_child_updated_at"]))>1e-6):
                    undo_possible = False; reason = "父组或拆分组已被后续操作修改，不能安全撤销"
            if row["undone_at"] is not None:
                reason = "已撤销"
            items.append({"id": int(row["id"]), "action": row["action"], "created_at": row["created_at"],
                          "undone_at": row["undone_at"], "undo_possible": undo_possible,
                          "reason": reason, "description": "合并候选组" if row["action"] == "merge" else "拆分候选组"})
        return {"items": items}
    finally:
        con.close()


@app.post("/api/photo-set-candidates/history/{history_id}/undo")
def undo_photo_set_candidate_history(history_id: int):
    con = db_connect()
    try:
        row = con.execute("SELECT * FROM photo_set_candidate_history WHERE id=?", (history_id,)).fetchone()
        if not row:
            raise HTTPException(404, "操作记录不存在")
        if row["undone_at"] is not None:
            raise HTTPException(409, "这条操作已经撤销")
        payload = json.loads(row["payload_json"] or "{}")
        now = time.time()
        with DB_LOCK:
            if row["action"] == "merge":
                target = con.execute("SELECT status,updated_at FROM photo_set_candidates WHERE id=?", (payload["target_id"],)).fetchone()
                if not target or target["status"] != "pending" or abs(float(target["updated_at"])-float(payload["expected_target_updated_at"]))>1e-6:
                    raise HTTPException(409, "合并后的主组已被后续操作修改，无法安全撤销")
                for cid in payload["merged_ids"]:
                    if cid == payload["target_id"]: continue
                    src = con.execute("SELECT status FROM photo_set_candidates WHERE id=?", (cid,)).fetchone()
                    if not src or src["status"] != "merged":
                        raise HTTPException(409, "来源候选组已被后续操作修改，无法安全撤销")
                for snap in payload["candidate_snapshots"]:
                    _restore_candidate_snapshot(con, snap)
                desc = "已撤销候选组合并，原候选组和成员已恢复"
            elif row["action"] == "split":
                parent_snap = payload["parent_before"]
                parent_id = int(parent_snap["row"]["id"])
                parent_now = con.execute("SELECT status,updated_at FROM photo_set_candidates WHERE id=?", (parent_id,)).fetchone()
                child_now = con.execute("SELECT status,updated_at FROM photo_set_candidates WHERE id=?", (payload["child_id"],)).fetchone()
                if (not parent_now or parent_now["status"] != "pending" or
                    abs(float(parent_now["updated_at"])-float(payload["expected_parent_updated_at"]))>1e-6 or
                    not child_now or child_now["status"] != "pending" or
                    abs(float(child_now["updated_at"])-float(payload["expected_child_updated_at"]))>1e-6):
                    raise HTTPException(409, "父组或拆分组已被后续操作修改，无法安全撤销")
                _restore_candidate_snapshot(con, parent_snap)
                con.execute("DELETE FROM photo_set_candidate_members WHERE candidate_id=?", (payload["child_id"],))
                con.execute("UPDATE photo_set_candidates SET status='undone',member_count=0,updated_at=? WHERE id=?",
                            (now, payload["child_id"]))
                desc = "已撤销候选组拆分，图片成员已回到原组"
            else:
                raise HTTPException(400, "不支持撤销这种操作")
            con.execute("UPDATE photo_set_candidate_history SET undone_at=? WHERE id=?", (now, history_id))
            con.commit()
        return {"ok": True, "message": desc}
    finally:
        con.close()


@app.post("/api/photo-set-candidates/{candidate_id}/confirm")
def confirm_photo_set_candidate(candidate_id: int, req: CandidateConfirmRequest):
    con = db_connect()
    try:
        candidate = con.execute("SELECT * FROM photo_set_candidates WHERE id=?", (candidate_id,)).fetchone()
        if not candidate or candidate["status"] != "pending":
            raise HTTPException(404, "待审核套图候选不存在或已处理")
        image_ids = [int(r[0]) for r in con.execute("""SELECT cm.image_id FROM photo_set_candidate_members cm
            JOIN images i ON i.id=cm.image_id WHERE cm.candidate_id=? AND i.status!='quarantined' ORDER BY cm.image_id""",
            (candidate_id,)).fetchall()]
        if not image_ids:
            raise HTTPException(400, "这个候选组没有可用图片")
        placeholders = ",".join("?" for _ in image_ids)
        overlap = con.execute(f"SELECT COUNT(*) FROM photo_group_members WHERE image_id IN ({placeholders})", image_ids).fetchone()[0]
        if overlap:
            raise HTTPException(409, f"其中有 {overlap} 张图片已经属于其他人工套图组，请先检查分组冲突")
        name = (req.name or candidate["name"]).strip()[:120]
        if not name:
            raise HTTPException(400, "套图名称不能为空")
        note = f"由元数据候选确认；来源：{candidate['source_label']}；线索类型：{_candidate_kind_label(candidate['source_kind'])}；置信说明：{candidate['confidence']}"
        now = time.time()
        with DB_LOCK:
            cur = con.execute("INSERT INTO photo_groups(name,note,created_at,updated_at) VALUES(?,?,?,?)",
                              (name, note, now, now))
            group_id = cur.lastrowid
            con.executemany("INSERT INTO photo_group_members(group_id,image_id,added_at) VALUES(?,?,?)",
                            [(group_id, image_id, now) for image_id in image_ids])
            con.execute("UPDATE photo_set_candidates SET status='confirmed',confirmed_group_id=?,updated_at=? WHERE id=?",
                        (group_id, now, candidate_id))
            con.commit()
        return {"ok": True, "group_id": group_id, "name": name, "count": len(image_ids),
                "message": "已建立人工套图组；原始图片仍在原位置，未移动或重命名。"}
    finally:
        con.close()


@app.post("/api/photo-set-candidates/{candidate_id}/reject")
def reject_photo_set_candidate(candidate_id: int):
    con = db_connect()
    try:
        candidate = con.execute("SELECT * FROM photo_set_candidates WHERE id=?", (candidate_id,)).fetchone()
        if not candidate or candidate["status"] != "pending":
            raise HTTPException(404, "待审核套图候选不存在或已处理")
        now = time.time()
        with DB_LOCK:
            # Release memberships only. The image records and original files are untouched.
            con.execute("DELETE FROM photo_set_candidate_members WHERE candidate_id=?", (candidate_id,))
            con.execute("UPDATE photo_set_candidates SET status='rejected',member_count=0,updated_at=? WHERE id=?",
                        (now, candidate_id))
            con.commit()
        return {"ok": True, "released": candidate["member_count"],
                "message": "已将该候选标记为不构成一套写真，图片已释放回图片库；没有删除或移动文件。"}
    finally:
        con.close()


@app.post("/api/photo-set-candidates/{candidate_id}/skip")
def skip_photo_set_candidate(candidate_id: int):
    con = db_connect()
    try:
        candidate = con.execute("SELECT * FROM photo_set_candidates WHERE id=?", (candidate_id,)).fetchone()
        if not candidate or candidate["status"] != "pending":
            raise HTTPException(404, "待审核套图候选不存在或已处理")
        con.execute("UPDATE photo_set_candidates SET status='skipped',updated_at=? WHERE id=?", (time.time(), candidate_id))
        con.commit()
        return {"ok": True}
    finally:
        con.close()


@app.post("/api/photo-set-candidates/{candidate_id}/resume")
def resume_photo_set_candidate(candidate_id: int):
    con = db_connect()
    try:
        candidate = con.execute("SELECT * FROM photo_set_candidates WHERE id=?", (candidate_id,)).fetchone()
        if not candidate or candidate["status"] != "skipped":
            raise HTTPException(404, "暂时跳过的套图候选不存在")
        con.execute("UPDATE photo_set_candidates SET status='pending',updated_at=? WHERE id=?", (time.time(), candidate_id))
        con.commit()
        return {"ok": True}
    finally:
        con.close()



# ---------------------------
# Stage 5: outfit recognition and classification
# ---------------------------

OUTFIT_CONSISTENCY_VALUES = {"unknown", "consistent", "possible_change", "multiple_outfits", "uncertain"}


def _normalise_ollama_base_url(value: str) -> str:
    value = (value or "http://127.0.0.1:11434").strip().rstrip("/")
    parsed = urllib.parse.urlparse(value)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise HTTPException(400, "为保护本地写真隐私，Ollama 地址只允许本机 http://127.0.0.1、localhost 或 ::1")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise HTTPException(400, "Ollama 地址格式无效")
    return value


def _ollama_json_request(base_url: str, endpoint: str, payload: Optional[dict] = None, timeout: int = 15) -> dict:
    url = base_url.rstrip("/") + endpoint
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data is not None else {}, method="GET" if data is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            raw = response.read()
        return json.loads(raw.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", "replace")[:1200]
        except Exception:
            pass
        raise RuntimeError(f"Ollama 返回 HTTP {exc.code}: {body or exc.reason}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"无法连接本机 Ollama：{exc.reason}。请确认 Ollama 正在运行。") from exc
    except TimeoutError as exc:
        raise RuntimeError("连接 Ollama 超时") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError("Ollama 返回的内容不是有效 JSON") from exc


SUPPORTED_OUTFIT_MODELS = ("qwen3-vl:4b", "qwen2.5vl:7b")


def _outfit_ollama_config(con: sqlite3.Connection) -> tuple[str, str, int, int]:
    base_url = get_app_state(con, "outfit_ollama_base_url", "http://127.0.0.1:11434")
    # Default to the user's selected primary model, while preserving an already saved 7B choice.
    model = get_app_state(con, "outfit_ollama_model", "qwen3-vl:4b") or "qwen3-vl:4b"
    if model not in SUPPORTED_OUTFIT_MODELS:
        model = "qwen3-vl:4b"
    try:
        num_ctx = int(get_app_state(con, "outfit_ollama_num_ctx", "8192"))
    except Exception:
        num_ctx = 8192
    try:
        batch_size = int(get_app_state(con, "outfit_ollama_batch_size", "3"))
    except Exception:
        batch_size = 3
    if num_ctx not in {4096, 8192, 12288}:
        num_ctx = 8192
    if batch_size not in {1, 2, 3}:
        batch_size = 3
    return base_url, model, num_ctx, batch_size


def _outfit_type_style_names(con: sqlite3.Connection, type_id: Optional[int], style_id: Optional[int]) -> tuple[str, str]:
    type_name = style_name = ""
    if type_id:
        row = con.execute("SELECT name FROM outfit_types WHERE id=?", (type_id,)).fetchone()
        if not row:
            raise HTTPException(400, "所选服装类型不存在")
        type_name = row["name"]
    if style_id:
        row = con.execute("SELECT name,type_id FROM outfit_styles WHERE id=?", (style_id,)).fetchone()
        if not row:
            raise HTTPException(400, "所选具体款式不存在")
        if type_id is None or int(row["type_id"]) != int(type_id):
            raise HTTPException(400, "具体款式必须属于当前选择的服装类型")
        style_name = row["name"]
    return type_name, style_name


def _outfit_pick_samples(rows: list[sqlite3.Row], limit: int = 6) -> list[sqlite3.Row]:
    if len(rows) <= limit:
        return rows
    indexes = sorted({round(i * (len(rows) - 1) / (limit - 1)) for i in range(limit)})
    return [rows[i] for i in indexes]


def _image_as_ollama_base64(path: Path, max_side: int = 896) -> str:
    with Image.open(path) as image:
        image.seek(0)
        image = ImageOps.exif_transpose(image)
        image.thumbnail((max_side, max_side))
        if image.mode not in {"RGB", "L"}:
            background = Image.new("RGB", image.size, "white")
            if "A" in image.getbands():
                background.paste(image, mask=image.getchannel("A"))
            else:
                background.paste(image.convert("RGB"))
            image = background
        elif image.mode == "L":
            image = image.convert("RGB")
        from io import BytesIO
        buf = BytesIO()
        image.save(buf, format="JPEG", quality=82, optimize=True)
        return base64.b64encode(buf.getvalue()).decode("ascii")


def _parse_ollama_outfit_content(content: str) -> dict:
    text_value = (content or "").strip()
    if text_value.startswith("```"):
        text_value = re.sub(r"^```(?:json)?\s*|\s*```$", "", text_value, flags=re.I | re.S).strip()
    try:
        result = json.loads(text_value)
    except Exception as exc:
        match = re.search(r"\{.*\}", text_value, re.S)
        if not match:
            raise RuntimeError("视觉模型没有返回可解析的 JSON 结果") from exc
        try:
            result = json.loads(match.group(0))
        except Exception as nested:
            raise RuntimeError("视觉模型返回的 JSON 格式不正确") from nested
    if not isinstance(result, dict):
        raise RuntimeError("视觉模型返回的数据不是 JSON 对象")
    consistency = str(result.get("consistency", "uncertain")).strip()
    if consistency not in OUTFIT_CONSISTENCY_VALUES:
        consistency = "uncertain"
    samples = result.get("samples", [])
    clean_samples = []
    if isinstance(samples, list):
        for item in samples[:6]:
            if not isinstance(item, dict):
                continue
            try:
                index = int(item.get("index", 0))
            except Exception:
                index = 0
            clean_samples.append({
                "index": index,
                "outfit_label": _metadata_text(item.get("outfit_label", ""), 40),
                "clothing_description": _metadata_text(item.get("clothing_description", ""), 500),
            })
    colors = result.get("main_colors", [])
    if not isinstance(colors, list):
        colors = []
    clean_colors = [_metadata_text(x, 40) for x in colors[:8] if _metadata_text(x, 40)]
    try:
        confidence = float(result.get("confidence", 0))
    except Exception:
        confidence = 0.0
    confidence = min(1.0, max(0.0, confidence))
    return {
        "outfit_type": _metadata_text(result.get("outfit_type", ""), 100),
        "outfit_style": _metadata_text(result.get("outfit_style", ""), 120),
        "main_colors": clean_colors,
        "consistency": consistency,
        "observations": _metadata_text(result.get("observations", ""), 1500),
        "samples": clean_samples,
        "confidence": confidence,
    }


def _ollama_call_for_outfit(base_url: str, model: str, prompt: str, images: list[str], num_ctx: int) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt, "images": images}],
        "format": "json",
        "stream": False,
        "keep_alive": "5m",
        "think": False,
        "options": {"temperature": 0, "num_ctx": num_ctx, "num_predict": 1800},
    }
    try:
        response = _ollama_json_request(base_url, "/api/chat", payload, timeout=300)
    except Exception as exc:
        message = str(exc)
        if "exceeds the available context size" in message.lower() or "context size" in message.lower():
            raise RuntimeError(
                f"Ollama 请求仍超过上下文限制（当前 num_ctx={num_ctx}，本批图片={len(images)} 张）。"
                "可以把每批图片数降到 1～2 张，或将上下文调整为 12288；请先确认显存余量。"
                f" 原始错误：{message}"
            ) from exc
        raise
    message = response.get("message") or {}
    content = message.get("content") or ""
    try:
        return _parse_ollama_outfit_content(content)
    except RuntimeError as exc:
        # Diagnostic-only detail: never include image base64 or the full request payload.
        raw_text = str(content).strip()
        preview = raw_text[:500] if raw_text else "<空字符串>"
        if len(raw_text) > 500:
            preview += "…（已截断）"
        metadata_keys = (
            "done_reason", "prompt_eval_count", "eval_count",
            "prompt_eval_duration", "eval_duration", "load_duration",
            "total_duration",
        )
        metadata = {
            key: response.get(key)
            for key in metadata_keys
            if response.get(key) is not None
        }
        thinking_text = str(message.get("thinking") or "").strip()
        thinking_preview = thinking_text[:200] + ("…" if len(thinking_text) > 200 else "")
        raise RuntimeError(
            f"{exc}；诊断信息：模型={model}，本批图片数={len(images)}，"
            f"num_ctx={num_ctx}，响应元数据={json.dumps(metadata, ensure_ascii=False)}，"
            f"thinking_present={bool(thinking_text)}，thinking 前200字符={thinking_preview!r}，"
            f"原始 content 前500字符={preview!r}"
        ) from exc


def _merge_outfit_batch_results(batch_results: list[dict], sample_records: list[dict],
                                base_url: str, model: str, num_ctx: int) -> dict:
    """Compare concise text summaries from image batches; fallback conservatively if synthesis fails."""
    compact = []
    for index, result in enumerate(batch_results, 1):
        compact.append({
            "batch": index,
            "outfit_type": result.get("outfit_type", ""),
            "outfit_style": result.get("outfit_style", ""),
            "main_colors": result.get("main_colors", [])[:5],
            "consistency": result.get("consistency", "uncertain"),
            "observations": str(result.get("observations", ""))[:500],
            "samples": [{
                "index": x.get("index"),
                "outfit_label": x.get("outfit_label", ""),
                "clothing_description": str(x.get("clothing_description", ""))[:220],
            } for x in result.get("samples", [])[:3]],
        })
    synthesis_prompt = (
        "你是写真服装审核助手。下面是同一个人工确认套图组中不同小批次的视觉分析摘要。"
        "请比较各批次的服装描述，给出整个样本集合的保守结论。人物相同或场景相同不能证明服装相同。"
        "若批次间服装明显不同，consistency=multiple_outfits；若有换装迹象但证据不充分，"
        "consistency=possible_change；若描述不足，使用 uncertain；只有服装确实一致才使用 consistent。"
        "不要编造服装款式。用简体中文，只返回 JSON。\n批次摘要："
        + json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
        + "\n字段：outfit_type、outfit_style、main_colors（数组）、consistency、observations、confidence。"
    )
    mapped_samples = [{**x["model_sample"], "image_id": int(x["image_id"])} for x in sample_records]
    if len(batch_results) == 1:
        merged = dict(batch_results[0])
        merged["samples"] = mapped_samples
        merged["batch_count"] = 1
        return merged
    try:
        response = _ollama_json_request(base_url, "/api/chat", {
            "model": model,
            "messages": [{"role": "user", "content": synthesis_prompt}],
            "format": "json",
            "stream": False,
            "keep_alive": "5m",
            "think": False,
            "options": {"temperature": 0, "num_ctx": num_ctx, "num_predict": 1000},
        }, timeout=180)
        merged = _parse_ollama_outfit_content(((response.get("message") or {}).get("content") or ""))
        merged["samples"] = mapped_samples
        merged["batch_count"] = len(batch_results)
        return merged
    except Exception as exc:
        # Do not lose successful image-batch analysis if the final text-only synthesis fails.
        type_values = [x.get("outfit_type", "").strip() for x in batch_results if x.get("outfit_type", "").strip()]
        style_values = [x.get("outfit_style", "").strip() for x in batch_results if x.get("outfit_style", "").strip()]
        colors = []
        for result in batch_results:
            for color in result.get("main_colors", []):
                if color and color not in colors:
                    colors.append(color)
        consistency_values = [x.get("consistency", "uncertain") for x in batch_results]
        if "multiple_outfits" in consistency_values:
            consistency = "multiple_outfits"
        elif "possible_change" in consistency_values:
            consistency = "possible_change"
        elif len(set(type_values)) > 1 or len(set(style_values)) > 1:
            consistency = "possible_change"
        elif "uncertain" in consistency_values or not consistency_values:
            consistency = "uncertain"
        else:
            consistency = "consistent"
        merged = {
            "outfit_type": max(set(type_values), key=type_values.count) if type_values else "",
            "outfit_style": max(set(style_values), key=style_values.count) if style_values else "",
            "main_colors": colors[:8],
            "consistency": consistency,
            "observations": "；".join(f"第{i+1}批：{x.get('observations','')}" for i, x in enumerate(batch_results))[:1500]
                + f"。跨批次综合判断请求未成功，已保留分批结果供人工核对（{type(exc).__name__}）。",
            "samples": mapped_samples,
            "confidence": min((float(x.get("confidence", 0)) for x in batch_results), default=0.0),
            "batch_count": len(batch_results),
            "synthesis_warning": str(exc)[:500],
        }
        return merged


def _analyze_one_outfit_group(workspace: Path, group_id: int, base_url: str, model: str,
                              num_ctx: int = 8192, batch_size: int = 3) -> tuple[dict, list[int], int]:
    con = db_connect()
    try:
        group = con.execute("SELECT * FROM photo_groups WHERE id=?", (group_id,)).fetchone()
        if not group:
            raise RuntimeError("套图分组不存在")
        rows = con.execute("""SELECT i.id,i.name,i.path,i.size,i.mtime,i.width,i.height,
            m.capture_time,m.camera_model FROM photo_group_members gm
            JOIN images i ON i.id=gm.image_id
            LEFT JOIN photo_metadata m ON m.image_id=i.id
            WHERE gm.group_id=? AND i.status!='quarantined'
            ORDER BY COALESCE(m.capture_epoch,i.mtime),i.id""", (group_id,)).fetchall()
        if not rows:
            raise RuntimeError("套图组没有可用图片")
        # Keep the previous representative-sampling policy: at most six images per group.
        samples = _outfit_pick_samples(rows, 6)
        sample_map = []
        for row in samples:
            path = Path(row["path"])
            if not path.is_file():
                continue
            try:
                image_b64 = _image_as_ollama_base64(path, max_side=768)
            except Exception:
                continue
            sample_map.append({
                "index": len(sample_map) + 1,
                "image_id": int(row["id"]),
                "name": row["name"],
                "capture_time": row["capture_time"] or "",
                "image": image_b64,
            })
        if not sample_map:
            raise RuntimeError("抽样图片均无法读取")

        batch_results = []
        for batch_no, offset in enumerate(range(0, len(sample_map), batch_size), 1):
            batch = sample_map[offset:offset + batch_size]
            batch_indexes = [x["index"] for x in batch]
            names_text = "\n".join(
                f"编号 {x['index']}：{x['name']}；拍摄时间：{x['capture_time'] or '未知'}"
                for x in batch
            )
            prompt = f"""你是写真服装整理助手。下面是同一个已人工确认套图组的第 {batch_no} 批样本，共 {len(batch)} 张。图片按编号 {', '.join(map(str, batch_indexes))} 对应。
只分析照片中可见的服装，不识别人物身份；人物、背景或姿势相同不等于服装相同。

文件信息：
{names_text}

请完成：
1. 判断主要服装大类和可见款式；证据不足写“待确认”或“未细分”。
2. 判断本批样本服装一致性。consistency 只能为 consistent、possible_change、multiple_outfits、uncertain。
3. samples 必须逐张返回本批的全局编号 {', '.join(map(str, batch_indexes))}，并填写 outfit_label 和 clothing_description。相同服装用相同标签。
4. 只对本批照片下结论，不推断未展示图片。
5. 简体中文，严格返回 JSON，不附加解释。

JSON 字段：outfit_type 字符串，outfit_style 字符串，main_colors 字符串数组，consistency 字符串，observations 字符串，samples 数组（每项含 index 整数、outfit_label 字符串、clothing_description 字符串），confidence 0 到 1 的数字。"""
            result = _ollama_call_for_outfit(
                base_url, model, prompt, [x["image"] for x in batch], num_ctx
            )
            valid_indexes = set(batch_indexes)
            result["samples"] = [x for x in result.get("samples", []) if x.get("index") in valid_indexes]
            batch_results.append(result)

        sample_records = []
        merged_samples_by_index = {}
        for result in batch_results:
            for item in result.get("samples", []):
                merged_samples_by_index[int(item["index"])] = item
        for item in sample_map:
            model_sample = merged_samples_by_index.get(item["index"], {
                "index": item["index"], "outfit_label": "", "clothing_description": "模型未返回该张样本描述"
            })
            sample_records.append({"image_id": item["image_id"], "model_sample": model_sample})

        merged = _merge_outfit_batch_results(batch_results, sample_records, base_url, model, num_ctx)
        merged["batch_size"] = batch_size
        merged["num_ctx"] = num_ctx
        return merged, [int(x["image_id"]) for x in sample_map], len(batch_results)
    finally:
        con.close()


def outfit_analysis_worker(workspace: Path, group_ids: list[int], base_url: str, model: str, num_ctx: int, batch_size: int):
    con = None
    try:
        con = sqlite3.connect(workspace / "catalog.sqlite3", timeout=30, check_same_thread=False)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys=ON")
        for gid in group_ids:
            with OUTFIT_LOCK:
                if OUTFIT_STATE["stop"]:
                    OUTFIT_STATE["message"] = "服装分析已由用户停止；已完成的组结果已保存"
                    break
                OUTFIT_STATE["current"] = f"套图组 #{gid}"
            try:
                result, sample_ids, batch_count = _analyze_one_outfit_group(workspace, gid, base_url, model, num_ctx, batch_size)
                now = time.time()
                with DB_LOCK:
                    con.execute("""INSERT INTO photo_group_outfit(group_id,ai_suggestion_json,ai_sample_ids_json,ai_model,ai_status,ai_error,last_ai_at,updated_at)
                        VALUES(?,?,?,?,'ok','',?,?)
                        ON CONFLICT(group_id) DO UPDATE SET ai_suggestion_json=excluded.ai_suggestion_json,
                        ai_sample_ids_json=excluded.ai_sample_ids_json,ai_model=excluded.ai_model,ai_status='ok',
                        ai_error='',last_ai_at=excluded.last_ai_at,updated_at=excluded.updated_at""",
                        (gid, json.dumps(result, ensure_ascii=False), json.dumps(sample_ids), model, now, now))
                    con.execute("UPDATE photo_groups SET updated_at=? WHERE id=?", (now, gid))
                    con.commit()
                with OUTFIT_LOCK:
                    OUTFIT_STATE["success"] += 1
            except Exception as exc:
                now = time.time()
                with DB_LOCK:
                    con.execute("""INSERT INTO photo_group_outfit(group_id,ai_status,ai_error,last_ai_at,updated_at)
                        VALUES(?,'error',?,?,?) ON CONFLICT(group_id) DO UPDATE SET
                        ai_status='error',ai_error=excluded.ai_error,last_ai_at=excluded.last_ai_at,updated_at=excluded.updated_at""",
                        (gid, f"{type(exc).__name__}: {exc}"[:1000], now, now))
                    con.execute("UPDATE photo_groups SET updated_at=? WHERE id=?", (now, gid))
                    con.commit()
                with OUTFIT_LOCK:
                    OUTFIT_STATE["errors"] += 1
            with OUTFIT_LOCK:
                OUTFIT_STATE["processed"] += 1
        with OUTFIT_LOCK:
            if OUTFIT_STATE["stop"]:
                pass
            elif OUTFIT_STATE["errors"]:
                OUTFIT_STATE["message"] = "服装分析结束，部分分组失败；可查看错误并单独重试"
            else:
                OUTFIT_STATE["message"] = "服装分析完成；请逐组核对 AI 建议并人工保存分类"
    except Exception as exc:
        with OUTFIT_LOCK:
            OUTFIT_STATE["message"] = f"服装分析任务失败：{type(exc).__name__}: {exc}"
    finally:
        if con is not None:
            con.close()
        with OUTFIT_LOCK:
            OUTFIT_STATE["running"] = False
            OUTFIT_STATE["finished"] = time.time()


def _classification_dict(con: sqlite3.Connection, group_id: int) -> dict:
    row = con.execute("""SELECT c.*,t.name AS outfit_type_name,s.name AS outfit_style_name
        FROM photo_group_outfit c LEFT JOIN outfit_types t ON t.id=c.outfit_type_id
        LEFT JOIN outfit_styles s ON s.id=c.outfit_style_id WHERE c.group_id=?""", (group_id,)).fetchone()
    if not row:
        return {"group_id": group_id, "outfit_type_id": None, "outfit_style_id": None,
                "outfit_type_name": "", "outfit_style_name": "", "consistency": "unknown",
                "main_colors": [], "notes": "", "review_status": "pending", "source": "manual",
                "confidence": None, "ai_suggestion": {}, "ai_sample_ids": [], "ai_model": "",
                "ai_status": "none", "ai_error": "", "updated_at": None, "reviewed_at": None}
    result = dict(row)
    for key, target in (("main_colors_json", "main_colors"), ("ai_suggestion_json", "ai_suggestion"), ("ai_sample_ids_json", "ai_sample_ids")):
        try:
            result[target] = json.loads(result.pop(key) or ("[]" if target != "ai_suggestion" else "{}"))
        except Exception:
            result[target] = [] if target != "ai_suggestion" else {}
    return result


@app.get("/api/outfit/summary")
def outfit_summary():
    con = db_connect()
    try:
        active = "NOT EXISTS (SELECT 1 FROM photo_group_merge_map mm WHERE mm.source_group_id=g.id)"
        total = con.execute(f"SELECT COUNT(*) FROM photo_groups g WHERE {active}").fetchone()[0]
        reviewed = con.execute(f"""SELECT COUNT(*) FROM photo_group_outfit c JOIN photo_groups g ON g.id=c.group_id
            WHERE c.review_status='reviewed' AND {active}""").fetchone()[0]
        ai_done = con.execute(f"""SELECT COUNT(*) FROM photo_group_outfit c JOIN photo_groups g ON g.id=c.group_id
            WHERE c.ai_status='ok' AND {active}""").fetchone()[0]
        flagged = con.execute(f"""SELECT COUNT(*) FROM photo_group_outfit c JOIN photo_groups g ON g.id=c.group_id
            WHERE c.consistency IN ('possible_change','multiple_outfits') AND {active}""").fetchone()[0]
        pending_ai = con.execute(f"""SELECT COUNT(*) FROM photo_groups g LEFT JOIN photo_group_outfit c ON c.group_id=g.id
            WHERE {active} AND (c.ai_status IS NULL OR c.ai_status IN ('none','error'))""").fetchone()[0]
        return {"groups": total, "reviewed": reviewed, "ai_done": ai_done, "change_flagged": flagged,
                "pending_ai": pending_ai, "manual_pending": max(0, total-reviewed)}
    finally:
        con.close()


@app.get("/api/outfit/taxonomy")
def outfit_taxonomy():
    con = db_connect()
    try:
        types = con.execute("SELECT * FROM outfit_types ORDER BY sort_order,name").fetchall()
        return {"types": [{"id": t["id"], "name": t["name"], "builtin": bool(t["is_builtin"]),
            "styles": [{"id": st["id"], "name": st["name"], "builtin": bool(st["is_builtin"])}
                for st in con.execute("SELECT * FROM outfit_styles WHERE type_id=? ORDER BY sort_order,name", (t["id"],)).fetchall()]}
            for t in types]}
    finally:
        con.close()


@app.post("/api/outfit/taxonomy/types")
def create_outfit_type(req: OutfitTypeCreateRequest):
    name = req.name.strip()
    if not name:
        raise HTTPException(400, "服装类型不能为空")
    con = db_connect()
    try:
        try:
            cur = con.execute("INSERT INTO outfit_types(name,sort_order,is_builtin,created_at) VALUES(?,100,0,?)", (name, time.time()))
            con.commit()
            return {"ok": True, "id": cur.lastrowid, "name": name}
        except sqlite3.IntegrityError:
            raise HTTPException(409, "这个服装类型已经存在")
    finally:
        con.close()


@app.post("/api/outfit/taxonomy/styles")
def create_outfit_style(req: OutfitStyleCreateRequest):
    name = req.name.strip()
    con = db_connect()
    try:
        if not con.execute("SELECT 1 FROM outfit_types WHERE id=?", (req.type_id,)).fetchone():
            raise HTTPException(404, "服装类型不存在")
        try:
            cur = con.execute("INSERT INTO outfit_styles(type_id,name,sort_order,is_builtin,created_at) VALUES(?,?,100,0,?)", (req.type_id, name, time.time()))
            con.commit()
            return {"ok": True, "id": cur.lastrowid, "name": name, "type_id": req.type_id}
        except sqlite3.IntegrityError:
            raise HTTPException(409, "这个具体款式已经存在")
    finally:
        con.close()


@app.get("/api/outfit/ollama/status")
def outfit_ollama_status():
    con = db_connect()
    try:
        base_url, model, num_ctx, batch_size = _outfit_ollama_config(con)
    finally:
        con.close()
    result = {"base_url": base_url, "model": model, "num_ctx": num_ctx, "batch_size": batch_size,
              "supported_models": list(SUPPORTED_OUTFIT_MODELS), "connected": False, "models": [], "error": ""}
    try:
        base_url = _normalise_ollama_base_url(base_url)
        data = _ollama_json_request(base_url, "/api/tags", timeout=5)
        result["connected"] = True
        result["models"] = [{"name": x.get("name", ""), "size": x.get("size", 0),
                             "family": ((x.get("details") or {}).get("family") or "")}
                            for x in data.get("models", []) if x.get("name")]
        installed = {x["name"] for x in result["models"]}
        result["selected_model_installed"] = model in installed
    except Exception as exc:
        result["error"] = str(exc)
        result["selected_model_installed"] = False
    return result


@app.post("/api/outfit/ollama/config")
def save_outfit_ollama_config(req: OutfitOllamaConfigRequest):
    base_url = _normalise_ollama_base_url(req.base_url)
    model = req.model.strip()
    if model not in SUPPORTED_OUTFIT_MODELS:
        raise HTTPException(400, "请选择 qwen3-vl:4b 或 qwen2.5vl:7b")
    if req.num_ctx not in {4096, 8192, 12288}:
        raise HTTPException(400, "上下文长度只能选择 4096、8192 或 12288")
    con = db_connect()
    try:
        with DB_LOCK:
            set_app_state(con, "outfit_ollama_base_url", base_url)
            set_app_state(con, "outfit_ollama_model", model)
            set_app_state(con, "outfit_ollama_num_ctx", str(req.num_ctx))
            set_app_state(con, "outfit_ollama_batch_size", str(req.batch_size))
            con.commit()
        return {"ok": True, "base_url": base_url, "model": model,
                "num_ctx": req.num_ctx, "batch_size": req.batch_size}
    finally:
        con.close()


@app.get("/api/outfit/groups")
def list_outfit_groups(page: int = 1, page_size: int = 12, status: str = "all"):
    page = max(1, page)
    page_size = min(30, max(1, page_size))
    if status not in {"all", "unclassified", "reviewed", "change_flagged", "ai_error", "ai_pending", "small_groups"}:
        raise HTTPException(400, "无效的服装分类筛选")
    con = db_connect()
    try:
        clauses = ["NOT EXISTS (SELECT 1 FROM photo_group_merge_map mm WHERE mm.source_group_id=g.id)"]
        if status == "unclassified":
            clauses.append("COALESCE(c.review_status,'pending')!='reviewed'")
        elif status == "reviewed":
            clauses.append("c.review_status='reviewed'")
        elif status == "change_flagged":
            clauses.append("c.consistency IN ('possible_change','multiple_outfits')")
        elif status == "ai_error":
            clauses.append("c.ai_status='error'")
        elif status == "ai_pending":
            clauses.append("COALESCE(c.ai_status,'none') IN ('none','stale')")
        elif status == "small_groups":
            clauses.append("""(SELECT COUNT(*) FROM photo_group_members gm2
                JOIN images i2 ON i2.id=gm2.image_id AND i2.status!='quarantined'
                WHERE gm2.group_id=g.id) <= 5""")
        where = "WHERE " + " AND ".join(clauses)
        sql = f"""SELECT g.id,g.name,g.note,g.created_at,g.updated_at,COUNT(i.id) AS count,
            c.review_status,c.consistency,c.ai_status,c.ai_model,c.ai_error,c.last_ai_at,
            t.name AS outfit_type_name,s.name AS outfit_style_name,c.main_colors_json,c.ai_suggestion_json
            FROM photo_groups g JOIN photo_group_members gm ON gm.group_id=g.id
            JOIN images i ON i.id=gm.image_id AND i.status!='quarantined'
            LEFT JOIN photo_group_outfit c ON c.group_id=g.id
            LEFT JOIN outfit_types t ON t.id=c.outfit_type_id LEFT JOIN outfit_styles s ON s.id=c.outfit_style_id
            {where} GROUP BY g.id ORDER BY CASE WHEN c.consistency IN ('multiple_outfits','possible_change') THEN 0
            WHEN c.review_status='reviewed' THEN 2 ELSE 1 END,g.updated_at DESC,g.id DESC"""
        total = con.execute(f"SELECT COUNT(*) FROM ({sql})", []).fetchone()[0]
        rows = con.execute(sql + " LIMIT ? OFFSET ?", [page_size, (page-1)*page_size]).fetchall()
        items = []
        for row in rows:
            item = dict(row)
            try: item["main_colors"] = json.loads(item.pop("main_colors_json") or "[]")
            except Exception: item["main_colors"] = []
            try: item["ai_suggestion"] = json.loads(item.pop("ai_suggestion_json") or "{}")
            except Exception: item["ai_suggestion"] = {}
            previews = con.execute("""SELECT i.id,i.name,i.path FROM photo_group_members gm JOIN images i ON i.id=gm.image_id
                WHERE gm.group_id=? AND i.status!='quarantined' ORDER BY i.id LIMIT 4""", (row["id"],)).fetchall()
            item["previews"] = [{"id": x["id"], "name": x["name"], "thumb": f"/api/thumb/{x['id']}"} for x in previews]
            item["review_status"] = item.get("review_status") or "pending"
            item["ai_status"] = item.get("ai_status") or "none"
            items.append(item)
        counts = {
            "all": con.execute("SELECT COUNT(*) FROM photo_groups g WHERE NOT EXISTS (SELECT 1 FROM photo_group_merge_map mm WHERE mm.source_group_id=g.id)").fetchone()[0],
            "unclassified": con.execute("""SELECT COUNT(*) FROM photo_groups g LEFT JOIN photo_group_outfit c ON c.group_id=g.id
                WHERE NOT EXISTS (SELECT 1 FROM photo_group_merge_map mm WHERE mm.source_group_id=g.id)
                AND COALESCE(c.review_status,'pending')!='reviewed'""").fetchone()[0],
            "reviewed": con.execute("""SELECT COUNT(*) FROM photo_group_outfit c JOIN photo_groups g ON g.id=c.group_id
                WHERE c.review_status='reviewed' AND NOT EXISTS (SELECT 1 FROM photo_group_merge_map mm WHERE mm.source_group_id=g.id)""").fetchone()[0],
            "change_flagged": con.execute("""SELECT COUNT(*) FROM photo_group_outfit c JOIN photo_groups g ON g.id=c.group_id
                WHERE c.consistency IN ('possible_change','multiple_outfits') AND NOT EXISTS (SELECT 1 FROM photo_group_merge_map mm WHERE mm.source_group_id=g.id)""").fetchone()[0],
            "ai_error": con.execute("""SELECT COUNT(*) FROM photo_group_outfit c JOIN photo_groups g ON g.id=c.group_id
                WHERE c.ai_status='error' AND NOT EXISTS (SELECT 1 FROM photo_group_merge_map mm WHERE mm.source_group_id=g.id)""").fetchone()[0],
            "ai_pending": con.execute("""SELECT COUNT(*) FROM photo_groups g LEFT JOIN photo_group_outfit c ON c.group_id=g.id
                WHERE NOT EXISTS (SELECT 1 FROM photo_group_merge_map mm WHERE mm.source_group_id=g.id)
                AND COALESCE(c.ai_status,'none') IN ('none','stale','error')""").fetchone()[0],
            "small_groups": con.execute("""SELECT COUNT(*) FROM photo_groups g
                WHERE NOT EXISTS (SELECT 1 FROM photo_group_merge_map mm WHERE mm.source_group_id=g.id)
                AND (SELECT COUNT(*) FROM photo_group_members gm JOIN images i ON i.id=gm.image_id AND i.status!='quarantined'
                    WHERE gm.group_id=g.id) BETWEEN 1 AND 5""").fetchone()[0],
        }
        return {"total": total, "page": page, "page_size": page_size, "status": status, "counts": counts, "items": items}
    finally:
        con.close()


def _photo_group_merge_snapshot(con: sqlite3.Connection, group_id: int) -> dict:
    row = con.execute("SELECT * FROM photo_groups WHERE id=?", (group_id,)).fetchone()
    if not row:
        raise HTTPException(404, f"套图组 #{group_id} 不存在")
    outfit = con.execute("SELECT * FROM photo_group_outfit WHERE group_id=?", (group_id,)).fetchone()
    return {
        "row": {k: row[k] for k in row.keys()},
        "members": [int(r[0]) for r in con.execute("SELECT image_id FROM photo_group_members WHERE group_id=? ORDER BY image_id", (group_id,)).fetchall()],
        "outfit": ({k: outfit[k] for k in outfit.keys()} if outfit else None),
        "candidate_refs": [{"candidate_id": int(r[0]), "confirmed_group_id": int(r[1])}
            for r in con.execute("SELECT id,confirmed_group_id FROM photo_set_candidates WHERE confirmed_group_id=?", (group_id,)).fetchall()],
    }


def _restore_photo_group_merge_snapshot(con: sqlite3.Connection, snapshot: dict) -> None:
    row = snapshot["row"]
    group_id = int(row["id"])
    cols = [k for k in row.keys() if k != "id"]
    con.execute("UPDATE photo_groups SET " + ",".join(f"{c}=?" for c in cols) + " WHERE id=?", [row[c] for c in cols] + [group_id])
    con.execute("DELETE FROM photo_group_members WHERE group_id=?", (group_id,))
    now = time.time()
    con.executemany("INSERT INTO photo_group_members(group_id,image_id,added_at) VALUES(?,?,?)",
                    [(group_id, int(image_id), now) for image_id in snapshot["members"]])
    outfit = snapshot.get("outfit")
    if outfit is None:
        con.execute("DELETE FROM photo_group_outfit WHERE group_id=?", (group_id,))
    else:
        keys = list(outfit.keys())
        placeholders = ",".join("?" for _ in keys)
        updates = ",".join(f"{k}=excluded.{k}" for k in keys if k != "group_id")
        con.execute(f"INSERT INTO photo_group_outfit({','.join(keys)}) VALUES({placeholders}) ON CONFLICT(group_id) DO UPDATE SET {updates}",
                    [outfit[k] for k in keys])
    for ref in snapshot.get("candidate_refs", []):
        con.execute("UPDATE photo_set_candidates SET confirmed_group_id=? WHERE id=?",
                    (int(ref["confirmed_group_id"]), int(ref["candidate_id"])))


@app.post("/api/outfit/groups/merge")
def merge_confirmed_outfit_groups(req: OutfitGroupMergeRequest):
    group_ids = list(dict.fromkeys(int(x) for x in req.group_ids))
    if len(group_ids) < 2:
        raise HTTPException(400, "至少选择两个已确认套图组才能合并")
    if req.target_id is not None and int(req.target_id) not in group_ids:
        raise HTTPException(400, "主套图组必须来自本次选择的组")
    con = db_connect()
    try:
        rows, members = {}, {}
        for gid in group_ids:
            row = con.execute("SELECT * FROM photo_groups WHERE id=?", (gid,)).fetchone()
            if not row:
                raise HTTPException(404, f"套图组 #{gid} 不存在")
            already = con.execute("SELECT target_group_id FROM photo_group_merge_map WHERE source_group_id=?", (gid,)).fetchone()
            if already:
                raise HTTPException(409, f"套图组 #{gid} 已合并到 #{already['target_group_id']}，请刷新列表")
            rows[gid] = row
            # Quarantined images remain in historical group membership for recovery,
            # but they are not active library items and must not block a merge.
            # Only active images are added to the merged target; snapshots below still
            # capture every original member (including quarantined ones) for undo.
            members[gid] = [int(r[0]) for r in con.execute(
                "SELECT gm.image_id FROM photo_group_members gm "
                "JOIN images i ON i.id=gm.image_id "
                "WHERE gm.group_id=? AND i.status!='quarantined' ORDER BY gm.image_id", (gid,)
            ).fetchall()]
            if not members[gid]:
                raise HTTPException(409, f"套图组「{row['name']}」没有可合并的有效图片（可能全部已隔离）")
        target_id = int(req.target_id) if req.target_id is not None else max(group_ids, key=lambda x: (len(members[x]), -group_ids.index(x)))
        for gid in group_ids:
            if gid != target_id and con.execute("SELECT 1 FROM photo_group_merge_map WHERE target_group_id=? LIMIT 1", (gid,)).fetchone():
                raise HTTPException(409, f"套图组 #{gid} 已作为其他合并的主组。为避免形成多层合并关系，请先撤销它之前的合并，或将它选为本次主组。")
        target_row = rows[target_id]
        # members[] already contains only non-quarantined images. Keep quarantined
        # records in their original groups/snapshots; they are deliberately excluded
        # from the active merged membership and never restored or moved by this action.
        union_members = sorted({image_id for ids in members.values() for image_id in ids})
        new_name = (req.name or target_row["name"]).strip()[:120]
        if not new_name:
            raise HTTPException(400, "合并后的套图名称不能为空")

        snapshots = [_photo_group_merge_snapshot(con, gid) for gid in group_ids]
        # Preserve a single existing classification only when the selected groups agree.
        classification_rows = []
        for gid in group_ids:
            c = con.execute("SELECT * FROM photo_group_outfit WHERE group_id=?", (gid,)).fetchone()
            if c and (c["outfit_type_id"] is not None or c["outfit_style_id"] is not None):
                classification_rows.append(c)
        class_keys = {(c["outfit_type_id"], c["outfit_style_id"]) for c in classification_rows}
        conflicting = len(class_keys) > 1
        now = time.time()
        with DB_LOCK:
            target_before = set(members[target_id])
            to_add = [image_id for image_id in union_members if image_id not in target_before]
            con.executemany("INSERT OR IGNORE INTO photo_group_members(group_id,image_id,added_at) VALUES(?,?,?)",
                            [(target_id, image_id, now) for image_id in to_add])
            con.execute("UPDATE photo_groups SET name=?,note=?,updated_at=? WHERE id=?",
                        (new_name, (target_row["note"] or "") + f"\n合并了 {len(group_ids)-1} 个套图组；原组记录保留，可撤销。", now, target_id))
            for source_id in group_ids:
                if source_id == target_id:
                    continue
                con.execute("INSERT INTO photo_group_merge_map(source_group_id,target_group_id,merged_at) VALUES(?,?,?)",
                            (source_id, target_id, now))
                con.execute("UPDATE photo_set_candidates SET confirmed_group_id=? WHERE confirmed_group_id=?",
                            (target_id, source_id))
            # Invalidate prior AI samples for the enlarged set. Human classification is retained only
            # when groups agree; otherwise the merged set must be reviewed again.
            target_class = con.execute("SELECT * FROM photo_group_outfit WHERE group_id=?", (target_id,)).fetchone()
            if conflicting:
                notes = "合并前各组服装分类存在冲突，请重新检查整组服装。"
                con.execute("""INSERT INTO photo_group_outfit(group_id,outfit_type_id,outfit_style_id,consistency,main_colors_json,notes,
                    review_status,source,ai_suggestion_json,ai_sample_ids_json,ai_model,ai_status,ai_error,updated_at)
                    VALUES(?,NULL,NULL,'unknown','[]',?,'pending','manual','{}','[]','', 'none','',?)
                    ON CONFLICT(group_id) DO UPDATE SET outfit_type_id=NULL,outfit_style_id=NULL,consistency='unknown',main_colors_json='[]',
                    notes=excluded.notes,review_status='pending',source='manual',ai_suggestion_json='{}',ai_sample_ids_json='[]',
                    ai_model='',ai_status='none',ai_error='',last_ai_at=NULL,reviewed_at=NULL,updated_at=excluded.updated_at""",
                    (target_id, notes, now))
            else:
                agreed = classification_rows[0] if classification_rows else target_class
                if agreed is not None:
                    # Carry an agreed type/style forward even when the selected target had no classification row.
                    values = {k: agreed[k] for k in agreed.keys()}
                    values.update({"group_id": target_id, "consistency": "unknown", "review_status": "pending",
                                   "source": "manual", "ai_suggestion_json": "{}", "ai_sample_ids_json": "[]",
                                   "ai_model": "", "ai_status": "none", "ai_error": "", "last_ai_at": None,
                                   "reviewed_at": None, "updated_at": now})
                    keys = list(values.keys())
                    placeholders = ",".join("?" for _ in keys)
                    updates = ",".join(f"{k}=excluded.{k}" for k in keys if k != "group_id")
                    con.execute(f"INSERT INTO photo_group_outfit({','.join(keys)}) VALUES({placeholders}) "
                                f"ON CONFLICT(group_id) DO UPDATE SET {updates}", [values[k] for k in keys])
                elif target_class:
                    con.execute("""UPDATE photo_group_outfit SET consistency='unknown',review_status='pending',ai_suggestion_json='{}',
                        ai_sample_ids_json='[]',ai_model='',ai_status='none',ai_error='',last_ai_at=NULL,reviewed_at=NULL,updated_at=?
                        WHERE group_id=?""", (now, target_id))
            payload = {"group_ids": group_ids, "target_id": target_id, "snapshots": snapshots,
                       "expected_target_updated_at": now}
            cur = con.execute("INSERT INTO photo_group_merge_history(payload_json,created_at) VALUES(?,?)",
                              (json.dumps(payload, ensure_ascii=False), now))
            history_id = cur.lastrowid
            con.commit()
        return {"ok": True, "history_id": history_id, "target_id": target_id, "merged_group_count": len(group_ids),
                "member_count": len(union_members), "duplicate_members_removed": sum(len(v) for v in members.values())-len(union_members),
                "name": new_name, "classification_conflict": conflicting,
                "message": "已合并已确认套图组。来源组保留为可恢复记录，原始图片未移动或修改。合并后的服装分类需要重新审核。"}
    finally:
        con.close()


@app.get("/api/outfit/group-merge-suggestions")
def confirmed_outfit_group_merge_suggestions(limit: int = 40, min_similarity: float = 0.80):
    """Find clusters of already-confirmed outfit groups linked by DINOv2 cross-group pairs.

    This is a review aid only. It never merges groups or changes their membership.
    The response groups connected group-pairs into components so the reviewer can
    inspect several potentially-related groups together, including their actual
    cross-group image matches.
    """
    limit = min(100, max(1, int(limit)))
    min_similarity = min(0.99, max(0.50, float(min_similarity)))
    con = db_connect()
    try:
        if get_app_state(con, "visual_pairs_stale", "0") == "1":
            return {"items": [], "stale": True,
                    "message": "视觉候选已过期。请先重新生成视觉候选，再检查已确认套图之间的关联。"}

        edge_rows = con.execute("""
            WITH cross_pairs AS (
                SELECT
                    CASE WHEN ma.group_id < mb.group_id THEN ma.group_id ELSE mb.group_id END AS group_a,
                    CASE WHEN ma.group_id < mb.group_id THEN mb.group_id ELSE ma.group_id END AS group_b,
                    p.image_a, p.image_b, p.similarity
                FROM visual_pairs p
                JOIN photo_group_members ma ON ma.image_id=p.image_a
                JOIN photo_group_members mb ON mb.image_id=p.image_b
                JOIN photo_groups ga ON ga.id=ma.group_id
                    AND NOT EXISTS (SELECT 1 FROM photo_group_merge_map mm WHERE mm.source_group_id=ga.id)
                JOIN photo_groups gb ON gb.id=mb.group_id
                    AND NOT EXISTS (SELECT 1 FROM photo_group_merge_map mm WHERE mm.source_group_id=gb.id)
                JOIN images ia ON ia.id=p.image_a AND ia.status!='quarantined'
                JOIN images ib ON ib.id=p.image_b AND ib.status!='quarantined'
                WHERE ma.group_id != mb.group_id
                  AND p.model=? AND p.similarity>=?
                  AND NOT EXISTS (SELECT 1 FROM visual_pair_exclusions e
                    WHERE e.image_a=p.image_a AND e.image_b=p.image_b AND e.model=p.model)
            )
            SELECT group_a,group_b,COUNT(*) AS cross_pair_count,
                   AVG(similarity) AS avg_similarity,MAX(similarity) AS max_similarity
            FROM cross_pairs
            GROUP BY group_a,group_b
            HAVING COUNT(*)>=2 OR MAX(similarity)>=0.94
            ORDER BY cross_pair_count DESC,max_similarity DESC,avg_similarity DESC
        """, (VISUAL_MODEL, min_similarity)).fetchall()

        if not edge_rows:
            return {"items": [], "stale": False, "min_similarity": min_similarity,
                    "group_count": 0, "edge_count": 0,
                    "message": "目前没有达到提示条件的已确认套图组关联。"}

        edges = []
        adjacency = defaultdict(set)
        for row in edge_rows:
            ga, gb = int(row["group_a"]), int(row["group_b"])
            edge = {
                "group_a": ga, "group_b": gb,
                "cross_pair_count": int(row["cross_pair_count"]),
                "avg_similarity": float(row["avg_similarity"] or 0),
                "max_similarity": float(row["max_similarity"] or 0),
            }
            edges.append(edge)
            adjacency[ga].add(gb)
            adjacency[gb].add(ga)

        # Build connected components of group-pair relations. Components are only
        # recommendation buckets; no transitive relation is treated as proof.
        unseen = set(adjacency)
        components = []
        while unseen:
            start = min(unseen)
            stack = [start]
            component = set()
            while stack:
                gid = stack.pop()
                if gid in component:
                    continue
                component.add(gid)
                unseen.discard(gid)
                stack.extend(adjacency.get(gid, set()) - component)
            comp_edges = [e for e in edges if e["group_a"] in component and e["group_b"] in component]
            components.append((component, comp_edges))

        components.sort(key=lambda item: (
            sum(e["cross_pair_count"] for e in item[1]),
            max((e["max_similarity"] for e in item[1]), default=0),
            len(item[0])
        ), reverse=True)

        items = []
        all_group_ids = sorted(adjacency)
        group_map = {}
        if all_group_ids:
            placeholders = ",".join("?" for _ in all_group_ids)
            group_rows = con.execute(f"""
                SELECT g.id,g.name,g.note,g.created_at,g.updated_at,
                       COUNT(DISTINCT i.id) AS count,
                       COALESCE(t.name,'') AS outfit_type_name,
                       COALESCE(s.name,'') AS outfit_style_name,
                       COALESCE(c.review_status,'pending') AS review_status,
                       COALESCE(c.consistency,'unknown') AS consistency,
                       COALESCE(c.ai_status,'none') AS ai_status
                FROM photo_groups g
                JOIN photo_group_members gm ON gm.group_id=g.id
                JOIN images i ON i.id=gm.image_id AND i.status!='quarantined'
                LEFT JOIN photo_group_outfit c ON c.group_id=g.id
                LEFT JOIN outfit_types t ON t.id=c.outfit_type_id
                LEFT JOIN outfit_styles s ON s.id=c.outfit_style_id
                WHERE g.id IN ({placeholders})
                  AND NOT EXISTS (SELECT 1 FROM photo_group_merge_map mm WHERE mm.source_group_id=g.id)
                GROUP BY g.id
            """, all_group_ids).fetchall()
            for row in group_rows:
                gid = int(row["id"])
                previews = con.execute("""
                    SELECT i.id,i.name,i.path FROM photo_group_members gm
                    JOIN images i ON i.id=gm.image_id
                    WHERE gm.group_id=? AND i.status!='quarantined'
                    ORDER BY i.id LIMIT 4
                """, (gid,)).fetchall()
                group_map[gid] = {
                    "id": gid, "name": row["name"], "count": int(row["count"]),
                    "outfit_type_name": row["outfit_type_name"],
                    "outfit_style_name": row["outfit_style_name"],
                    "review_status": row["review_status"],
                    "consistency": row["consistency"], "ai_status": row["ai_status"],
                    "previews": [{"id": int(p["id"]), "name": p["name"],
                                  "thumb": f"/api/thumb/{p['id']}"} for p in previews],
                }

        # Cross-group evidence is fetched for the strongest edges in each component.
        for component, comp_edges in components[:limit]:
            comp_edges.sort(key=lambda e: (e["cross_pair_count"], e["max_similarity"], e["avg_similarity"]), reverse=True)
            component_groups = [group_map[gid] for gid in sorted(component) if gid in group_map]
            evidence_edges = []
            for edge in comp_edges[:20]:
                ga, gb = edge["group_a"], edge["group_b"]
                matches = con.execute("""
                    SELECT
                        CASE WHEN ma.group_id=? THEN p.image_a ELSE p.image_b END AS group_a_image_id,
                        CASE WHEN ma.group_id=? THEN p.image_b ELSE p.image_a END AS group_b_image_id,
                        p.similarity
                    FROM visual_pairs p
                    JOIN photo_group_members ma ON ma.image_id=p.image_a
                    JOIN photo_group_members mb ON mb.image_id=p.image_b
                    JOIN photo_groups gma ON gma.id=ma.group_id
                        AND NOT EXISTS (SELECT 1 FROM photo_group_merge_map mm WHERE mm.source_group_id=gma.id)
                    JOIN photo_groups gmb ON gmb.id=mb.group_id
                        AND NOT EXISTS (SELECT 1 FROM photo_group_merge_map mm WHERE mm.source_group_id=gmb.id)
                    JOIN images ia ON ia.id=p.image_a AND ia.status!='quarantined'
                    JOIN images ib ON ib.id=p.image_b AND ib.status!='quarantined'
                    WHERE ((ma.group_id=? AND mb.group_id=?) OR (ma.group_id=? AND mb.group_id=?))
                      AND p.model=? AND p.similarity>=?
                      AND NOT EXISTS (SELECT 1 FROM visual_pair_exclusions e
                        WHERE e.image_a=p.image_a AND e.image_b=p.image_b AND e.model=p.model)
                    ORDER BY p.similarity DESC LIMIT 6
                """, (ga, ga, ga, gb, gb, ga, VISUAL_MODEL, min_similarity)).fetchall()
                image_ids = sorted({int(m["group_a_image_id"]) for m in matches} |
                                    {int(m["group_b_image_id"]) for m in matches})
                image_map = {}
                if image_ids:
                    ph = ",".join("?" for _ in image_ids)
                    image_map = {int(r["id"]): image_to_dict(r) for r in con.execute(
                        f"SELECT * FROM images WHERE id IN ({ph})", image_ids).fetchall()}
                cross_pairs = [{
                    "a": image_map[int(m["group_a_image_id"])],
                    "b": image_map[int(m["group_b_image_id"])],
                    "similarity": float(m["similarity"]),
                } for m in matches if int(m["group_a_image_id"]) in image_map and int(m["group_b_image_id"]) in image_map]
                evidence_edges.append({
                    **edge,
                    "group_a_name": group_map.get(ga, {}).get("name", f"套图组 #{ga}"),
                    "group_b_name": group_map.get(gb, {}).get("name", f"套图组 #{gb}"),
                    "cross_pairs": cross_pairs,
                })
            items.append({
                "cluster_id": "-".join(str(g["id"]) for g in component_groups),
                "groups": component_groups,
                "edges": evidence_edges,
                "group_count": len(component_groups),
                "edge_count": len(comp_edges),
                "total_cross_pair_count": sum(e["cross_pair_count"] for e in comp_edges),
                "max_similarity": max((e["max_similarity"] for e in comp_edges), default=0),
                "avg_similarity": (sum(e["avg_similarity"] * e["cross_pair_count"] for e in comp_edges) /
                                   max(1, sum(e["cross_pair_count"] for e in comp_edges))),
                "note": "这些组通过视觉近邻关系连接；连通关系只是查找线索，不代表所有组必然属于同一套写真。请逐组对照图片后再选择合并。",
            })

        return {"items": items, "stale": False, "min_similarity": min_similarity,
                "group_count": len(adjacency), "edge_count": len(edges),
                "message": "已确认套图关联建议仅用于人工查找，不会自动合并。"}
    finally:
        con.close()


@app.get("/api/outfit/group-merge-history")
def outfit_group_merge_history(limit: int = 10):
    limit = min(30, max(1, limit))
    con = db_connect()
    try:
        rows = con.execute("SELECT * FROM photo_group_merge_history ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        items = []
        for row in rows:
            payload = json.loads(row["payload_json"] or "{}")
            target_id = int(payload.get("target_id", 0))
            target = con.execute("SELECT updated_at FROM photo_groups WHERE id=?", (target_id,)).fetchone()
            possible = row["undone_at"] is None and target is not None and abs(float(target[0])-float(payload.get("expected_target_updated_at", -1))) < 1e-6
            if possible:
                for source_id in payload.get("group_ids", []):
                    if int(source_id) == target_id:
                        continue
                    mapped = con.execute("SELECT target_group_id FROM photo_group_merge_map WHERE source_group_id=?", (source_id,)).fetchone()
                    if not mapped or int(mapped[0]) != target_id:
                        possible = False
                        break
            items.append({"id": int(row["id"]), "created_at": row["created_at"], "undone_at": row["undone_at"],
                          "undo_possible": possible, "target_id": target_id,
                          "group_count": len(payload.get("group_ids", [])),
                          "reason": "可撤销" if possible else ("已撤销" if row["undone_at"] else "相关套图组已被后续修改，不能安全撤销")})
        return {"items": items}
    finally:
        con.close()


@app.post("/api/outfit/group-merge-history/{history_id}/undo")
def undo_outfit_group_merge(history_id: int):
    con = db_connect()
    try:
        hist = con.execute("SELECT * FROM photo_group_merge_history WHERE id=?", (history_id,)).fetchone()
        if not hist:
            raise HTTPException(404, "套图组合并记录不存在")
        if hist["undone_at"] is not None:
            raise HTTPException(409, "这次套图组合并已经撤销")
        payload = json.loads(hist["payload_json"] or "{}")
        target_id = int(payload["target_id"])
        target = con.execute("SELECT updated_at FROM photo_groups WHERE id=?", (target_id,)).fetchone()
        if not target or abs(float(target[0])-float(payload["expected_target_updated_at"])) > 1e-6:
            raise HTTPException(409, "合并后的主套图组已经被后续操作修改，无法安全撤销")
        for source_id in payload["group_ids"]:
            source_id = int(source_id)
            if source_id == target_id:
                continue
            mapped = con.execute("SELECT target_group_id FROM photo_group_merge_map WHERE source_group_id=?", (source_id,)).fetchone()
            if not mapped or int(mapped[0]) != target_id:
                raise HTTPException(409, "来源套图组已经被后续操作修改，无法安全撤销")
        with DB_LOCK:
            for snap in payload["snapshots"]:
                _restore_photo_group_merge_snapshot(con, snap)
            for source_id in payload["group_ids"]:
                if int(source_id) != target_id:
                    con.execute("DELETE FROM photo_group_merge_map WHERE source_group_id=?", (int(source_id),))
            con.execute("UPDATE photo_group_merge_history SET undone_at=? WHERE id=?", (time.time(), history_id))
            con.commit()
        return {"ok": True, "message": "已撤销套图组的合并，原有组、成员和分类状态均已恢复。"}
    finally:
        con.close()


@app.get("/api/outfit/groups/{group_id}")
def get_outfit_group(group_id: int, page: int = 1, page_size: int = 60):
    page = max(1, page)
    page_size = min(120, max(1, page_size))
    con = db_connect()
    try:
        group = con.execute("SELECT * FROM photo_groups WHERE id=?", (group_id,)).fetchone()
        if not group:
            raise HTTPException(404, "人工套图组不存在")
        merged = con.execute("SELECT target_group_id FROM photo_group_merge_map WHERE source_group_id=?", (group_id,)).fetchone()
        if merged:
            raise HTTPException(409, f"该套图组已合并到 #{merged['target_group_id']}，请打开合并后的主组")
        total = con.execute("""SELECT COUNT(*) FROM photo_group_members gm JOIN images i ON i.id=gm.image_id
            WHERE gm.group_id=? AND i.status!='quarantined'""", (group_id,)).fetchone()[0]
        rows = con.execute("""SELECT i.*,m.capture_time,m.camera_model,m.lens_model,m.title
            FROM photo_group_members gm JOIN images i ON i.id=gm.image_id
            LEFT JOIN photo_metadata m ON m.image_id=i.id
            WHERE gm.group_id=? AND i.status!='quarantined' ORDER BY COALESCE(m.capture_epoch,i.mtime),i.id
            LIMIT ? OFFSET ?""", (group_id, page_size, (page-1)*page_size)).fetchall()
        images = []
        for row in rows:
            item = image_to_dict(row)
            item.update({"capture_time": row["capture_time"] or "", "camera_model": row["camera_model"] or "",
                         "lens_model": row["lens_model"] or "", "title": row["title"] or ""})
            images.append(item)
        classification = _classification_dict(con, group_id)
        sample_ids = set(classification.get("ai_sample_ids", []))
        samples = []
        for sample in (classification.get("ai_suggestion") or {}).get("samples", []):
            image_id = sample.get("image_id")
            img_row = con.execute("SELECT id,name FROM images WHERE id=?", (image_id,)).fetchone() if image_id else None
            if img_row:
                samples.append({**sample, "name": img_row["name"], "thumb": f"/api/thumb/{img_row['id']}"})
        return {"group": dict(group), "total": total, "page": page, "page_size": page_size,
                "items": images, "classification": classification, "ai_samples": samples}
    finally:
        con.close()


@app.put("/api/outfit/groups/{group_id}/classification")
def save_outfit_classification(group_id: int, req: OutfitClassificationRequest):
    if req.consistency not in OUTFIT_CONSISTENCY_VALUES:
        raise HTTPException(400, "服装一致性状态无效")
    colors = [_metadata_text(x, 40) for x in req.main_colors[:8] if _metadata_text(x, 40)]
    con = db_connect()
    try:
        if not con.execute("SELECT 1 FROM photo_groups WHERE id=?", (group_id,)).fetchone():
            raise HTTPException(404, "人工套图组不存在")
        merged = con.execute("SELECT target_group_id FROM photo_group_merge_map WHERE source_group_id=?", (group_id,)).fetchone()
        if merged:
            raise HTTPException(409, f"该套图组已合并到 #{merged['target_group_id']}，请在主组中修改分类")
        type_name, style_name = _outfit_type_style_names(con, req.outfit_type_id, req.outfit_style_id)
        now = time.time()
        with DB_LOCK:
            con.execute("""INSERT INTO photo_group_outfit(group_id,outfit_type_id,outfit_style_id,consistency,main_colors_json,notes,
                review_status,source,updated_at,reviewed_at)
                VALUES(?,?,?,?,?,?,'reviewed','manual',?,?)
                ON CONFLICT(group_id) DO UPDATE SET outfit_type_id=excluded.outfit_type_id,
                outfit_style_id=excluded.outfit_style_id,consistency=excluded.consistency,main_colors_json=excluded.main_colors_json,
                notes=excluded.notes,review_status='reviewed',source='manual',updated_at=excluded.updated_at,reviewed_at=excluded.reviewed_at""",
                (group_id, req.outfit_type_id, req.outfit_style_id, req.consistency,
                 json.dumps(colors, ensure_ascii=False), req.notes.strip(), now, now))
            con.execute("UPDATE photo_groups SET updated_at=? WHERE id=?", (now, group_id))
            con.commit()
        return {"ok": True, "group_id": group_id, "outfit_type": type_name, "outfit_style": style_name,
                "message": "服装分类已保存为人工审核结果"}
    finally:
        con.close()


@app.post("/api/outfit/ollama/test")
def test_outfit_ollama(group_id: int = 0):
    con = db_connect()
    try:
        base_url, model, num_ctx, batch_size = _outfit_ollama_config(con)
        if not model:
            raise HTTPException(400, "请先选择并保存本地视觉模型")
        tags = _ollama_json_request(_normalise_ollama_base_url(base_url), "/api/tags", timeout=5)
        installed = {x.get("name", "") for x in tags.get("models", [])}
        if model not in installed:
            raise HTTPException(400, f"本机尚未安装 {model}。请在 PowerShell 运行：ollama pull {model}")
        if group_id <= 0:
            row = con.execute("SELECT id FROM photo_groups ORDER BY id LIMIT 1").fetchone()
            if not row:
                raise HTTPException(400, "还没有人工确认的套图组，无法用真实照片测试视觉模型")
            group_id = int(row["id"])
    finally:
        con.close()
    try:
        result, sample_ids, batch_count = _analyze_one_outfit_group(current_workspace(), group_id, _normalise_ollama_base_url(base_url), model, num_ctx, batch_size)
        return {"ok": True, "group_id": group_id, "sample_count": len(sample_ids), "batch_count": batch_count,
                "num_ctx": num_ctx, "batch_size": batch_size, "suggestion": result,
                "message": "视觉模型已成功接收本地图片并返回服装分析结果；尚未写入人工分类。"}
    except Exception as exc:
        raise HTTPException(502, f"视觉模型测试失败：{exc}")


@app.post("/api/outfit/analysis/start")
def start_outfit_analysis(req: OutfitAnalysisRequest):
    if SCAN_STATE["running"] or HASH_STATE["running"] or SIMILARITY_STATE["running"] or VISUAL_STATE["running"] or METADATA_STATE["running"]:
        raise HTTPException(409, "请等待扫描、指纹、元数据或视觉检索任务结束")
    group_ids = sorted(set(int(x) for x in req.group_ids))
    con = db_connect()
    try:
        base_url, model, num_ctx, batch_size = _outfit_ollama_config(con)
        if not model:
            raise HTTPException(400, "尚未配置视觉模型，请先选择一个模型。")
        tags = _ollama_json_request(_normalise_ollama_base_url(base_url), "/api/tags", timeout=5)
        installed = {x.get("name", "") for x in tags.get("models", [])}
        if model not in installed:
            raise HTTPException(400, f"本机尚未安装 {model}。请在 PowerShell 运行：ollama pull {model}")
        found = con.execute(f"SELECT COUNT(*) FROM photo_groups WHERE id IN ({','.join('?' for _ in group_ids)})", group_ids).fetchone()[0]
        if found != len(group_ids):
            raise HTTPException(400, "部分套图组不存在，请刷新列表")
        groups_with_members = con.execute(f"""SELECT COUNT(*) FROM photo_groups g WHERE g.id IN ({','.join('?' for _ in group_ids)})
            AND EXISTS (SELECT 1 FROM photo_group_members gm JOIN images i ON i.id=gm.image_id
            WHERE gm.group_id=g.id AND i.status!='quarantined')""", group_ids).fetchone()[0]
        if groups_with_members != len(group_ids):
            raise HTTPException(400, "部分套图组没有可用图片")
    finally:
        con.close()
    base_url = _normalise_ollama_base_url(base_url)
    with OUTFIT_LOCK:
        if OUTFIT_STATE["running"]:
            raise HTTPException(409, "服装分析任务已经在运行")
        OUTFIT_STATE.update({"running": True, "stop": False, "processed": 0, "total": len(group_ids),
            "success": 0, "errors": 0, "current": "", "model": model, "num_ctx": num_ctx, "batch_size": batch_size,
            "started": time.time(), "finished": None, "message": "正在分析已确认套图的服装"})
    workspace = current_workspace()
    threading.Thread(target=outfit_analysis_worker, args=(workspace, group_ids, base_url, model, num_ctx, batch_size), daemon=True).start()
    return {"ok": True, "groups": len(group_ids), "model": model, "num_ctx": num_ctx, "batch_size": batch_size,
            "message": f"已启动本地服装分析；模型 {model}，上下文 {num_ctx}，每批最多 {batch_size} 张；图片只发送到本机 Ollama。"}


@app.get("/api/outfit/analysis/status")
def outfit_analysis_status():
    with OUTFIT_LOCK:
        return dict(OUTFIT_STATE)


@app.post("/api/outfit/analysis/stop")
def stop_outfit_analysis():
    with OUTFIT_LOCK:
        if OUTFIT_STATE["running"]:
            OUTFIT_STATE["stop"] = True
            OUTFIT_STATE["message"] = "正在停止服装分析……"
    return {"ok": True}


@app.post("/api/outfit/groups/{group_id}/split")
def split_confirmed_photo_group(group_id: int, req: PhotoGroupSplitRequest):
    with OUTFIT_LOCK:
        if OUTFIT_STATE["running"]:
            raise HTTPException(409, "服装 AI 分析正在运行，请结束或停止分析后再拆分套图")
    image_ids = sorted(set(req.image_ids))
    name = req.name.strip()
    if not name:
        raise HTTPException(400, "新套图名称不能为空")
    con = db_connect()
    try:
        parent = con.execute("SELECT * FROM photo_groups WHERE id=?", (group_id,)).fetchone()
        if not parent:
            raise HTTPException(404, "原套图组不存在")
        merged = con.execute("SELECT target_group_id FROM photo_group_merge_map WHERE source_group_id=?", (group_id,)).fetchone()
        has_merged_sources = con.execute("SELECT 1 FROM photo_group_merge_map WHERE target_group_id=? LIMIT 1", (group_id,)).fetchone()
        if merged or has_merged_sources:
            target = int(merged['target_group_id']) if merged else group_id
            raise HTTPException(409, f"该套图组参与了尚未撤销的合并（主组 #{target}），请先撤销合并再拆分")
        current_members = [int(r[0]) for r in con.execute("SELECT image_id FROM photo_group_members WHERE group_id=?", (group_id,)).fetchall()]
        if len(image_ids) >= len(current_members):
            raise HTTPException(400, "拆分后原套图必须至少保留一张图片")
        if not set(image_ids).issubset(set(current_members)):
            raise HTTPException(400, "所选图片中有成员不属于当前套图组")
        now = time.time()
        old_class = con.execute("SELECT * FROM photo_group_outfit WHERE group_id=?", (group_id,)).fetchone()
        old_class_json = json.dumps(dict(old_class) if old_class else {}, ensure_ascii=False)
        with DB_LOCK:
            cur = con.execute("INSERT INTO photo_groups(name,note,created_at,updated_at) VALUES(?,?,?,?)",
                (name, f"由套图组「{parent['name']}」人工拆分；待重新检查服装分类", now, now))
            new_id = int(cur.lastrowid)
            con.executemany("INSERT INTO photo_group_members(group_id,image_id,added_at) VALUES(?,?,?)",
                [(new_id, image_id, now) for image_id in image_ids])
            con.executemany("DELETE FROM photo_group_members WHERE group_id=? AND image_id=?",
                [(group_id, image_id) for image_id in image_ids])
            con.execute("UPDATE photo_groups SET updated_at=? WHERE id=?", (now, group_id))
            # Splitting changes outfit composition; require both resulting groups to be classified again.
            con.execute("""UPDATE photo_group_outfit SET outfit_type_id=NULL,outfit_style_id=NULL,consistency='unknown',
                review_status='pending',source='manual',confidence=NULL,updated_at=?,reviewed_at=NULL,ai_status=CASE WHEN ai_status='none' THEN 'none' ELSE 'stale' END WHERE group_id=?""",
                (now, group_id))
            curh = con.execute("""INSERT INTO photo_group_split_history(parent_group_id,new_group_id,image_ids_json,old_classification_json,
                parent_updated_at_after,new_updated_at_after,created_at) VALUES(?,?,?,?,?,?,?)""",
                (group_id, new_id, json.dumps(image_ids), old_class_json, now, now, now))
            con.commit()
        return {"ok": True, "new_group_id": new_id, "split_count": len(image_ids),
                "remaining_count": len(current_members)-len(image_ids), "history_id": curh.lastrowid,
                "message": "已将勾选图片拆成新的人工套图组；原文件不移动，两个组都需要重新核对分类。"}
    finally:
        con.close()


@app.post("/api/outfit/split-history/{history_id}/undo")
def undo_confirmed_group_split(history_id: int):
    con = db_connect()
    try:
        hist = con.execute("SELECT * FROM photo_group_split_history WHERE id=?", (history_id,)).fetchone()
        if not hist:
            raise HTTPException(404, "拆分记录不存在")
        if hist["undone_at"] is not None:
            raise HTTPException(409, "这次拆分已经撤销")
        parent_id = int(hist["parent_group_id"]); child_id = int(hist["new_group_id"])
        merge_involvement = con.execute("""SELECT 1 FROM photo_group_merge_map
            WHERE source_group_id IN (?,?) OR target_group_id IN (?,?) LIMIT 1""",
            (parent_id, child_id, parent_id, child_id)).fetchone()
        if merge_involvement:
            raise HTTPException(409, "拆分涉及的套图组参与了尚未撤销的合并，请先撤销合并后再撤销拆分")
        parent = con.execute("SELECT updated_at FROM photo_groups WHERE id=?", (hist["parent_group_id"],)).fetchone()
        child = con.execute("SELECT updated_at FROM photo_groups WHERE id=?", (hist["new_group_id"],)).fetchone()
        if (not parent or not child or abs(float(parent["updated_at"])-float(hist["parent_updated_at_after"]))>1e-6
            or abs(float(child["updated_at"])-float(hist["new_updated_at_after"]))>1e-6):
            raise HTTPException(409, "拆分后的组已经被进一步修改，无法安全自动撤销")
        image_ids = json.loads(hist["image_ids_json"] or "[]")
        now = time.time()
        with DB_LOCK:
            con.executemany("DELETE FROM photo_group_members WHERE group_id=? AND image_id=?",
                [(hist["new_group_id"], x) for x in image_ids])
            con.executemany("INSERT OR IGNORE INTO photo_group_members(group_id,image_id,added_at) VALUES(?,?,?)",
                [(hist["parent_group_id"], x, now) for x in image_ids])
            con.execute("DELETE FROM photo_group_outfit WHERE group_id=?", (hist["new_group_id"],))
            con.execute("DELETE FROM photo_groups WHERE id=?", (hist["new_group_id"],))
            con.execute("UPDATE photo_groups SET updated_at=? WHERE id=?", (now, hist["parent_group_id"]))
            old_class = json.loads(hist["old_classification_json"] or "{}")
            if old_class:
                cols = list(old_class.keys())
                con.execute(f"INSERT OR REPLACE INTO photo_group_outfit({','.join(cols)}) VALUES({','.join('?' for _ in cols)})",
                    [old_class[k] for k in cols])
            con.execute("UPDATE photo_group_split_history SET undone_at=? WHERE id=?", (now, history_id))
            con.commit()
        return {"ok": True, "message": "已撤销套图拆分；图片成员和拆分前分类已恢复。"}
    finally:
        con.close()


@app.get("/api/visual/status")
def visual_status():
    with VISUAL_LOCK:
        result = dict(VISUAL_STATE)
    con = db_connect()
    try:
        result["near_similarity_ready"] = get_app_state(con, "near_similarity_ready", "0") == "1"
        result["near_review_completed"] = get_app_state(con, "near_review_completed", "0") == "1"
        result["near_similarity_truncated"] = get_app_state(con, "near_similarity_truncated", "0") == "1"
        result["visual_pairs_stale"] = get_app_state(con, "visual_pairs_stale", "0") == "1"
        result["metadata_ready"] = get_app_state(con, "metadata_ready", "0") == "1"
        result["metadata_sessions_built"] = get_app_state(con, "metadata_sessions_built", "0") == "1"
        result["visual_feature_count"] = con.execute("SELECT COUNT(*) FROM visual_features f JOIN images i ON i.id=f.image_id WHERE f.model=? AND f.vector IS NOT NULL AND f.status='ok' AND i.status!='quarantined'", (VISUAL_MODEL,)).fetchone()[0]
    finally:
        con.close()
    try:
        import importlib.util
        result["torch_installed"] = importlib.util.find_spec("torch") is not None
    except Exception:
        result["torch_installed"] = False
    return result


@app.post("/api/visual/start")
def start_visual():
    if SCAN_STATE["running"] or HASH_STATE["running"] or SIMILARITY_STATE["running"] or METADATA_STATE["running"]:
        raise HTTPException(409, "请等待扫描、哈希、元数据或近似图片分析结束")
    con = db_connect()
    try:
        image_count = con.execute("SELECT COUNT(*) FROM images WHERE status!='quarantined'").fetchone()[0]
        near_ready = get_app_state(con, "near_similarity_ready", "0") == "1"
        near_review_completed = get_app_state(con, "near_review_completed", "0") == "1"
        metadata_ready = get_app_state(con, "metadata_ready", "0") == "1"
        metadata_sessions_built = get_app_state(con, "metadata_sessions_built", "0") == "1"
    finally:
        con.close()
    if not near_ready or not near_review_completed:
        raise HTTPException(409, "请先完成第一阶段：相似图片去重分析和人工审核。")
    if not metadata_ready or not metadata_sessions_built:
        raise HTTPException(409, "请先完成元数据分析，并生成拍摄批次候选，再进行视觉检索。")
    if image_count < 2:
        raise HTTPException(400, "图片库至少需要两张图片才能计算视觉特征")
    with VISUAL_LOCK:
        if VISUAL_STATE["running"]:
            raise HTTPException(409, "视觉特征计算已经在运行")
        VISUAL_STATE.update({"running": True, "stop": False, "stage": "starting",
            "processed": 0, "total": 0, "errors": 0, "pairs": 0,
            "current": "", "started": time.time(), "finished": None,
            "message": "准备计算视觉特征"})
    workspace = current_workspace()
    threading.Thread(target=visual_worker, args=(workspace,), daemon=True).start()
    return {"ok": True, "model": VISUAL_MODEL}


@app.post("/api/visual/stop")
def stop_visual():
    with VISUAL_LOCK:
        if VISUAL_STATE["running"]:
            VISUAL_STATE["stop"] = True
            VISUAL_STATE["message"] = "正在停止视觉特征计算……"
    return {"ok": True}


@app.get("/api/visual/pairs")
def visual_pairs(
    page: int = 1,
    page_size: int = 60,
    min_similarity: float = 0.70,
    show_excluded: bool = False,
    metadata_scope: str = "all",
):
    """Paginated visual candidates. By default, only unexcluded (accepted/pending) pairs are shown."""
    page = max(1, page)
    page_size = min(100, max(1, page_size))
    min_similarity = min(0.99, max(0.0, min_similarity))
    con = db_connect()
    try:
        stale = get_app_state(con, "visual_pairs_stale", "0") == "1"
        metadata_ready = get_app_state(con, "metadata_ready", "0") == "1"
        metadata_sessions_built = get_app_state(con, "metadata_sessions_built", "0") == "1"
        if stale or not metadata_ready or not metadata_sessions_built:
            return {"total": 0, "base_total": 0, "excluded_total": 0, "page": page,
                    "page_size": page_size, "min_similarity": min_similarity, "show_excluded": show_excluded,
                    "metadata_scope": metadata_scope, "items": [], "stale": True,
                    "metadata_ready": metadata_ready, "metadata_sessions_built": metadata_sessions_built,
                    "visual_pairs_stale": stale}
        scope_sql = "" if metadata_scope == "all" else " AND p.metadata_scope=?"
        scope_args = [] if metadata_scope == "all" else [metadata_scope]
        base_total = con.execute(
            "SELECT COUNT(*) FROM visual_pairs p JOIN images a ON a.id=p.image_a JOIN images b ON b.id=p.image_b WHERE p.model=? AND p.similarity>=? AND a.status!='quarantined' AND b.status!='quarantined'" + scope_sql,
            [VISUAL_MODEL, min_similarity] + scope_args,
        ).fetchone()[0]
        excluded_total = con.execute("""SELECT COUNT(*) FROM visual_pairs p
            JOIN visual_pair_exclusions e ON e.image_a=p.image_a AND e.image_b=p.image_b AND e.model=p.model
            JOIN images a ON a.id=p.image_a JOIN images b ON b.id=p.image_b
            WHERE p.model=? AND p.similarity>=? AND a.status!='quarantined' AND b.status!='quarantined'""" + scope_sql, [VISUAL_MODEL, min_similarity] + scope_args).fetchone()[0]
        total = excluded_total if show_excluded else max(0, base_total - excluded_total)
        if show_excluded:
            join_review = "JOIN visual_pair_exclusions r ON r.image_a=p.image_a AND r.image_b=p.image_b AND r.model=p.model"
        else:
            join_review = "LEFT JOIN visual_pair_exclusions r ON r.image_a=p.image_a AND r.image_b=p.image_b AND r.model=p.model"
        review_filter = "" if show_excluded else "AND r.image_a IS NULL"
        rows = con.execute(f"""SELECT p.similarity,p.metadata_scope,p.metadata_reason,a.*,b.id AS b_id,b.path AS b_path,b.name AS b_name,
            b.ext AS b_ext,b.size AS b_size,b.mtime AS b_mtime,b.width AS b_width,b.height AS b_height,
            b.exif_json AS b_exif_json,b.status AS b_status FROM visual_pairs p
            JOIN images a ON a.id=p.image_a JOIN images b ON b.id=p.image_b
            {join_review}
            WHERE p.model=? AND p.similarity>=? AND a.status!='quarantined' AND b.status!='quarantined' {review_filter} {scope_sql}
            ORDER BY p.similarity DESC,p.image_a,p.image_b LIMIT ? OFFSET ?""",
            [VISUAL_MODEL, min_similarity] + scope_args + [page_size, (page - 1) * page_size]).fetchall()
        items = []
        for r in rows:
            a = {k: r[k] for k in ["id", "path", "name", "ext", "size", "mtime", "width", "height", "exif_json", "status"]}
            b = {"id": r["b_id"], "path": r["b_path"], "name": r["b_name"], "ext": r["b_ext"],
                 "size": r["b_size"], "mtime": r["b_mtime"], "width": r["b_width"], "height": r["b_height"],
                 "exif_json": r["b_exif_json"], "status": r["b_status"]}
            def pack_image(x):
                return {"id": x["id"], "name": x["name"], "path": x["path"], "ext": x["ext"],
                        "size": x["size"], "width": x["width"], "height": x["height"],
                        "exif": json.loads(x["exif_json"] or "{}"), "status": x["status"],
                        "thumb": f"/api/thumb/{x['id']}"}
            items.append({"similarity": r["similarity"], "metadata_scope": r["metadata_scope"],
                          "metadata_reason": r["metadata_reason"], "a": pack_image(a), "b": pack_image(b),
                          "excluded": bool(show_excluded)})
        return {"total": total, "base_total": base_total, "excluded_total": excluded_total,
                "page": page, "page_size": page_size, "min_similarity": min_similarity,
                "show_excluded": show_excluded, "metadata_scope": metadata_scope, "stale": False, "items": items,
                "metadata_ready": metadata_ready, "metadata_sessions_built": metadata_sessions_built,
                "visual_pairs_stale": stale}
    finally:
        con.close()


@app.post("/api/visual/pairs/review")
def review_visual_pairs(req: VisualPairReviewRequest):
    """Persist false-positive exclusions; unchecked pairs remain accepted candidates by default."""
    con = db_connect()
    excluded = 0
    restored = 0
    missing = 0
    now = time.time()
    try:
        with DB_LOCK:
            for item in req.items:
                image_a, image_b = sorted((int(item.image_a), int(item.image_b)))
                if image_a == image_b:
                    continue
                exists = con.execute("""SELECT 1 FROM visual_pairs
                    WHERE image_a=? AND image_b=? AND model=?""",
                    (image_a, image_b, VISUAL_MODEL)).fetchone()
                if not exists:
                    missing += 1
                    continue
                if item.exclude:
                    con.execute("""INSERT INTO visual_pair_exclusions(image_a,image_b,model,excluded_at)
                        VALUES(?,?,?,?) ON CONFLICT(image_a,image_b,model)
                        DO NOTHING""",
                        (image_a, image_b, VISUAL_MODEL, now))
                    excluded += 1
                else:
                    cur = con.execute("DELETE FROM visual_pair_exclusions WHERE image_a=? AND image_b=? AND model=?",
                                      (image_a, image_b, VISUAL_MODEL))
                    restored += cur.rowcount
            con.commit()
        return {"ok": True, "excluded": excluded, "restored": restored, "missing": missing}
    finally:
        con.close()


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _quality_recommendation(rows: list[sqlite3.Row]) -> tuple[int, str]:
    """Suggest one version to retain; this is a recommendation, not an automatic quality verdict."""
    def rank(row):
        pixels = int(row["width"] or 0) * int(row["height"] or 0)
        try:
            exif_count = len(json.loads(row["exif_json"] or "{}"))
        except Exception:
            exif_count = 0
        size = int(row["size"] or 0)
        return (pixels, exif_count, size)
    best = max(rows, key=rank)
    peers = [r for r in rows if int(r["id"]) != int(best["id"])]
    if peers and rank(best)[0] > max(rank(r)[0] for r in peers):
        reason = "像素总量最高"
    elif peers and rank(best)[1] > max(rank(r)[1] for r in peers):
        reason = "EXIF 字段较完整（分辨率相近）"
    elif peers and rank(best)[2] > max(rank(r)[2] for r in peers):
        reason = "文件体积较大（分辨率与 EXIF 相近）"
    else:
        reason = "按分辨率、EXIF 数量和文件大小综合推荐；建议人工确认"
    return int(best["id"]), reason


def _build_duplicate_clusters(con: sqlite3.Connection) -> dict:
    """Build constrained connected components from kept dHash pairs.

    Excluded pairs are cannot-link constraints: two components are never merged
    if that would place an explicitly excluded pair in the same cluster.
    Components touched by a blocked transitive merge are marked conflict and
    will not be moved automatically.
    """
    edges = con.execute("""SELECT p.image_a,p.image_b,p.distance
        FROM near_pairs p
        JOIN images a ON a.id=p.image_a JOIN images b ON b.id=p.image_b
        LEFT JOIN near_pair_exclusions e ON e.image_a=p.image_a AND e.image_b=p.image_b
        WHERE e.image_a IS NULL AND a.status!='quarantined' AND b.status!='quarantined'
        ORDER BY p.distance ASC,p.image_a,p.image_b""").fetchall()
    excluded_rows = con.execute("""SELECT e.image_a,e.image_b FROM near_pair_exclusions e
        JOIN near_pairs p ON p.image_a=e.image_a AND p.image_b=e.image_b
        JOIN images a ON a.id=e.image_a JOIN images b ON b.id=e.image_b
        WHERE a.status!='quarantined' AND b.status!='quarantined'""").fetchall()
    cannot = {tuple(sorted((int(r["image_a"]), int(r["image_b"])))) for r in excluded_rows}
    parent: dict[int, int] = {}
    members: dict[int, set[int]] = {}
    conflict_links: list[tuple[int, int]] = []

    def find(x: int) -> int:
        parent.setdefault(x, x)
        members.setdefault(x, {x})
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]

    def has_cannot(left: set[int], right: set[int]) -> bool:
        # The pair graph is usually small (hundreds of pairs), so this direct
        # constraint check is simple and robust.
        for a in left:
            for b in right:
                if tuple(sorted((a, b))) in cannot:
                    return True
        return False

    for edge in edges:
        a, b = int(edge["image_a"]), int(edge["image_b"])
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        if has_cannot(members[ra], members[rb]):
            conflict_links.append((a, b))
            continue
        # Union by size.
        if len(members[ra]) < len(members[rb]):
            ra, rb = rb, ra
        parent[rb] = ra
        members[ra].update(members.pop(rb))

    conflict_roots = set()
    for a, b in conflict_links:
        conflict_roots.add(find(a))
        conflict_roots.add(find(b))

    components: dict[int, list[int]] = defaultdict(list)
    for image_id in list(parent):
        components[find(image_id)].append(image_id)

    # Preserve already-prepared groups (and the user's keeper choices), while
    # still allowing newly introduced/changed pair components to be added.
    existing = con.execute("SELECT COUNT(*) FROM duplicate_clusters WHERE status IN ('pending','conflict','partial')").fetchone()[0]
    now = time.time()
    created = 0
    conflict_groups = 0
    for root_id, ids in components.items():
        ids = sorted(set(ids))
        if len(ids) < 2:
            continue
        placeholders = ",".join("?" for _ in ids)
        image_rows = con.execute(f"SELECT * FROM images WHERE id IN ({placeholders})", ids).fetchall()
        if len(image_rows) != len(ids):
            continue
        keep_id, _reason = _quality_recommendation(image_rows)
        key = hashlib.sha1(",".join(map(str, ids)).encode("ascii")).hexdigest()
        is_conflict = root_id in conflict_roots
        status = "conflict" if is_conflict else "pending"
        reason = "存在被你排除的配对与其他相似关系形成传递冲突；为避免误移动，本组暂不自动隔离。" if is_conflict else ""
        existing_cluster = con.execute("SELECT id,status FROM duplicate_clusters WHERE cluster_key=?", (key,)).fetchone()
        if existing_cluster and existing_cluster["status"] in {"pending", "partial", "conflict"}:
            # Do not reset a keeper selection or partial-move state.
            conflict_groups += int(existing_cluster["status"] == "conflict")
            continue
        if existing_cluster:
            cluster_id = int(existing_cluster["id"])
            con.execute("""UPDATE duplicate_clusters SET status=?,keep_image_id=?,conflict_reason=?,updated_at=?
                WHERE id=?""", (status, keep_id, reason, now, cluster_id))
            con.execute("DELETE FROM duplicate_cluster_members WHERE cluster_id=?", (cluster_id,))
        else:
            cur = con.execute("""INSERT INTO duplicate_clusters(cluster_key,status,keep_image_id,conflict_reason,created_at,updated_at)
                VALUES(?,?,?,?,?,?)""", (key, status, keep_id, reason, now, now))
            cluster_id = int(cur.lastrowid)
        con.executemany("INSERT INTO duplicate_cluster_members(cluster_id,image_id) VALUES(?,?)",
                        [(cluster_id, image_id) for image_id in ids])
        created += 1
        conflict_groups += int(is_conflict)
    con.commit()
    return {"created": created, "existing": int(existing), "accepted_pairs": len(edges),
            "excluded_pairs": len(cannot), "conflict_links": len(conflict_links),
            "conflict_groups": conflict_groups}


def _cleanup_group_dict(con: sqlite3.Connection, row: sqlite3.Row) -> dict:
    members = con.execute("""SELECT i.* FROM duplicate_cluster_members m
        JOIN images i ON i.id=m.image_id WHERE m.cluster_id=? ORDER BY i.id""", (row["id"],)).fetchall()
    keep_id = row["keep_image_id"]
    active_members = [m for m in members if m["status"] != "quarantined"]
    recommended_id, reason = _quality_recommendation(active_members or members)
    return {
        "id": row["id"], "status": row["status"], "keep_image_id": keep_id,
        "recommended_keep_id": recommended_id, "recommendation_reason": reason,
        "conflict_reason": row["conflict_reason"],
        "members": [image_to_dict(m) for m in members],
        "move_count": max(0, len(active_members) - 1),
    }


def _validate_quarantine_dir(quarantine_dir: Path, con: sqlite3.Connection) -> None:
    if quarantine_dir.exists() and not quarantine_dir.is_dir():
        raise HTTPException(400, "隔离目标路径已存在，但它不是文件夹")
    rows = con.execute("SELECT path FROM images WHERE status!='quarantined'").fetchall()
    parents = sorted({Path(r["path"]).expanduser().resolve().parent for r in rows}, key=lambda p: len(p.parts))
    if not parents:
        raise HTTPException(400, "图片库中没有可移动的原始图片")
    # Prefer the explicitly remembered scan root, then fall back to the
    # common path of indexed image directories (for legacy V0.3.3 databases).
    remembered_root = get_app_state(con, "source_root", "")
    common = None
    if remembered_root:
        try:
            common = Path(remembered_root).expanduser().resolve()
            if _is_relative_to(quarantine_dir, common):
                raise HTTPException(400, f"隔离目录不能位于图片源目录内部：{common}")
        except HTTPException:
            raise
        except Exception:
            common = None
    if common is None:
        try:
            common = Path(os.path.commonpath([str(p) for p in parents])).resolve()
        except Exception:
            common = None
    if common is not None and len(common.parts) > 1 and _is_relative_to(quarantine_dir, common):
        raise HTTPException(400, f"隔离目录不能放在图片源目录内部。推断出的共同图片目录为：{common}。请选它之外的位置。")
    for parent in parents:
        if _is_relative_to(quarantine_dir, parent):
            raise HTTPException(400, f"隔离目录不能放在原图所在文件夹内部：{parent}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _move_verified(source: Path, destination: Path, expected_sha: Optional[str]) -> str:
    """Move a file into quarantine. Cross-volume moves copy+verify before unlinking source."""
    if not source.is_file():
        raise FileNotFoundError(f"源文件不存在：{source}")
    if destination.exists():
        raise FileExistsError(f"隔离目标已存在：{destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    source_sha = expected_sha or _sha256_file(source)
    if _sha256_file(source) != source_sha:
        raise RuntimeError("源文件内容与数据库记录不一致，已取消移动")
    try:
        same_device = source.stat().st_dev == destination.parent.stat().st_dev
    except Exception:
        same_device = False
    if same_device:
        os.replace(source, destination)
    else:
        temp = destination.with_name(destination.name + ".partial-" + uuid.uuid4().hex)
        try:
            shutil.copy2(source, temp)
            if temp.stat().st_size != source.stat().st_size or _sha256_file(temp) != source_sha:
                raise RuntimeError("跨磁盘复制校验失败，原文件未删除")
            os.replace(temp, destination)
            source.unlink()
        finally:
            try:
                if temp.exists():
                    temp.unlink()
            except Exception:
                pass
    return source_sha


@app.get("/api/cleanup/status")
def cleanup_status():
    con = db_connect()
    try:
        active = con.execute("SELECT COUNT(*) FROM images WHERE status!='quarantined'").fetchone()[0]
        quarantined = con.execute("SELECT COUNT(*) FROM images WHERE status='quarantined'").fetchone()[0]
        accepted = con.execute("""SELECT COUNT(*) FROM near_pairs p
            JOIN images a ON a.id=p.image_a JOIN images b ON b.id=p.image_b
            LEFT JOIN near_pair_exclusions e ON e.image_a=p.image_a AND e.image_b=p.image_b
            WHERE e.image_a IS NULL AND a.status!='quarantined' AND b.status!='quarantined'""").fetchone()[0]
        excluded = con.execute("""SELECT COUNT(*) FROM near_pairs p
            JOIN near_pair_exclusions e ON e.image_a=p.image_a AND e.image_b=p.image_b
            JOIN images a ON a.id=p.image_a JOIN images b ON b.id=p.image_b
            WHERE a.status!='quarantined' AND b.status!='quarantined'""").fetchone()[0]
        pending = con.execute("SELECT COUNT(*) FROM duplicate_clusters WHERE status IN ('pending','partial')").fetchone()[0]
        conflicts = con.execute("SELECT COUNT(*) FROM duplicate_clusters WHERE status='conflict'").fetchone()[0]
        moved = con.execute("SELECT COUNT(*) FROM quarantine_moves WHERE status='moved'").fetchone()[0]
        default_dir = current_workspace() / "重复照片隔离区"
        return {"active_images": active, "quarantined_images": quarantined,
                "accepted_pairs": accepted, "excluded_pairs": excluded,
                "pending_groups": pending, "conflict_groups": conflicts,
                "moved_files": moved, "default_quarantine_dir": str(default_dir),
                "near_review_completed": get_app_state(con, "near_review_completed", "0") == "1",
                "visual_pairs_stale": get_app_state(con, "visual_pairs_stale", "0") == "1"}
    finally:
        con.close()


@app.post("/api/cleanup/prepare")
def prepare_cleanup():
    if SCAN_STATE["running"] or HASH_STATE["running"] or SIMILARITY_STATE["running"] or VISUAL_STATE["running"] or METADATA_STATE["running"] or OUTFIT_STATE["running"]:
        raise HTTPException(409, "请先等待扫描、指纹、近似分析、元数据和视觉分析任务结束")
    con = db_connect()
    try:
        if get_app_state(con, "near_similarity_ready", "0") != "1" or get_app_state(con, "near_review_completed", "0") != "1":
            raise HTTPException(409, "请先完成第一阶段 dHash 相似图片审核。")
        result = _build_duplicate_clusters(con)
        accepted_active_pairs = con.execute("""SELECT COUNT(*) FROM near_pairs p
            JOIN images a ON a.id=p.image_a JOIN images b ON b.id=p.image_b
            LEFT JOIN near_pair_exclusions e ON e.image_a=p.image_a AND e.image_b=p.image_b
            WHERE e.image_a IS NULL AND a.status!='quarantined' AND b.status!='quarantined'""").fetchone()[0]
        set_app_state(con, "cleanup_prepared_pair_count", str(accepted_active_pairs))
        con.commit()
        pending = con.execute("SELECT COUNT(*) FROM duplicate_clusters WHERE status IN ('pending','partial')").fetchone()[0]
        conflicts = con.execute("SELECT COUNT(*) FROM duplicate_clusters WHERE status='conflict'").fetchone()[0]
        result.update({"pending_groups": pending, "conflict_groups": conflicts})
        return result
    finally:
        con.close()


@app.get("/api/cleanup/groups")
def cleanup_groups(page: int = 1, page_size: int = 20):
    page = max(1, page)
    page_size = min(50, max(1, page_size))
    con = db_connect()
    try:
        total = con.execute("SELECT COUNT(*) FROM duplicate_clusters WHERE status IN ('pending','conflict','partial')").fetchone()[0]
        rows = con.execute("SELECT * FROM duplicate_clusters WHERE status IN ('pending','conflict','partial') ORDER BY status DESC,id LIMIT ? OFFSET ?",
                           (page_size, (page - 1) * page_size)).fetchall()
        return {"total": total, "page": page, "page_size": page_size,
                "items": [_cleanup_group_dict(con, r) for r in rows]}
    finally:
        con.close()


@app.post("/api/cleanup/keep")
def cleanup_keep(req: CleanupKeepRequest):
    con = db_connect()
    try:
        row = con.execute("SELECT status FROM duplicate_clusters WHERE id=?", (req.cluster_id,)).fetchone()
        if not row:
            raise HTTPException(404, "重复图片组不存在")
        member = con.execute("""SELECT i.status FROM duplicate_cluster_members m
            JOIN images i ON i.id=m.image_id WHERE m.cluster_id=? AND m.image_id=?""",
            (req.cluster_id, req.keep_image_id)).fetchone()
        if not member:
            raise HTTPException(400, "指定保留的图片不属于这个重复组")
        if member["status"] == "quarantined":
            raise HTTPException(400, "这张图片已经在隔离区，不能设为保留版本")
        con.execute("UPDATE duplicate_clusters SET keep_image_id=?,updated_at=? WHERE id=?",
                    (req.keep_image_id, time.time(), req.cluster_id))
        con.commit()
        return {"ok": True, "cluster_id": req.cluster_id, "keep_image_id": req.keep_image_id}
    finally:
        con.close()


@app.post("/api/cleanup/move")
def cleanup_move(req: CleanupMoveRequest):
    if SCAN_STATE["running"] or HASH_STATE["running"] or SIMILARITY_STATE["running"] or VISUAL_STATE["running"] or METADATA_STATE["running"] or OUTFIT_STATE["running"]:
        raise HTTPException(409, "请等待所有后台分析任务结束后再移动文件")
    con = db_connect()
    moved_files = 0
    moved_groups = 0
    errors = []
    skipped_conflicts = 0
    try:
        quarantine_dir = Path(req.quarantine_dir).expanduser().resolve()
        _validate_quarantine_dir(quarantine_dir, con)
        groups = con.execute("SELECT * FROM duplicate_clusters WHERE status IN ('pending','conflict','partial') ORDER BY id").fetchall()
        if not groups:
            raise HTTPException(400, "没有待清理的重复图片组。请先生成重复图片组。")
        for group in groups:
            if group["status"] == "conflict":
                skipped_conflicts += 1
                continue
            member_rows = con.execute("""SELECT i.* FROM duplicate_cluster_members m
                JOIN images i ON i.id=m.image_id WHERE m.cluster_id=? ORDER BY i.id""", (group["id"],)).fetchall()
            keep_id = group["keep_image_id"]
            if keep_id is None or keep_id not in {int(r["id"]) for r in member_rows}:
                errors.append(f"组 {group['id']} 未指定保留图片")
                continue
            group_success = True
            for row in member_rows:
                image_id = int(row["id"])
                if image_id == int(keep_id) or row["status"] == "quarantined":
                    continue
                source = Path(row["path"])
                destination = quarantine_dir / f"group_{group['id']}" / f"{image_id}_{source.name}"
                now = time.time()
                cur = con.execute("""INSERT INTO quarantine_moves(cluster_id,image_id,original_path,quarantine_path,original_status,sha256,status)
                    VALUES(?,?,?,?,?,?, 'moving')""",
                    (group["id"], image_id, str(source), str(destination), str(row["status"] or "ok"), row["sha256"]))
                move_id = int(cur.lastrowid)
                con.commit()
                try:
                    sha = _move_verified(source, destination, row["sha256"])
                    con.execute("UPDATE images SET path=?,status='quarantined' WHERE id=?",
                                (str(destination), image_id))
                    con.execute("UPDATE quarantine_moves SET status='moved',sha256=?,moved_at=?,error='' WHERE id=?",
                                (sha, time.time(), move_id))
                    con.commit()
                    moved_files += 1
                except Exception as exc:
                    con.execute("UPDATE quarantine_moves SET status='failed',error=? WHERE id=?",
                                (str(exc)[:500], move_id))
                    con.commit()
                    errors.append(f"图片 {image_id}：{exc}")
                    group_success = False
            if group_success:
                con.execute("UPDATE duplicate_clusters SET status='moved',updated_at=? WHERE id=?",
                            (time.time(), group["id"]))
                con.commit()
                moved_groups += 1
            else:
                con.execute("UPDATE duplicate_clusters SET status='partial',updated_at=? WHERE id=?",
                            (time.time(), group["id"]))
                con.commit()
        remaining_accepted_pairs = con.execute("""SELECT COUNT(*) FROM near_pairs p
            JOIN images a ON a.id=p.image_a JOIN images b ON b.id=p.image_b
            LEFT JOIN near_pair_exclusions e ON e.image_a=p.image_a AND e.image_b=p.image_b
            WHERE e.image_a IS NULL AND a.status!='quarantined' AND b.status!='quarantined'""").fetchone()[0]
        set_app_state(con, "cleanup_prepared_pair_count", str(remaining_accepted_pairs))
        if moved_files:
            # Quarantining changes the active image set. Invalidate metadata batches
            # and visual pairs, but keep reusable DINOv2 feature vectors.
            con.execute("DELETE FROM metadata_sessions")
            set_app_state(con, "metadata_ready", "0")
            set_app_state(con, "metadata_sessions_built", "0")
            con.execute("DELETE FROM visual_pairs")
            set_app_state(con, "visual_pairs_stale", "1")
            con.commit()
            with VISUAL_LOCK:
                VISUAL_STATE.update({"running": False, "stage": "stale", "processed": 0,
                    "total": 0, "pairs": 0, "message": f"已隔离 {moved_files} 张重复副本；旧视觉候选已清空，已有特征保留。下次点击视觉检索将复用特征重新生成候选。"})
        return {"ok": True, "moved_files": moved_files, "moved_groups": moved_groups,
                "skipped_conflict_groups": skipped_conflicts, "errors": errors,
                "quarantine_dir": str(quarantine_dir)}
    finally:
        con.close()


@app.get("/api/cleanup/quarantine")
def cleanup_quarantine(page: int = 1, page_size: int = 50):
    page = max(1, page)
    page_size = min(100, max(1, page_size))
    con = db_connect()
    try:
        total = con.execute("SELECT COUNT(*) FROM quarantine_moves WHERE status='moved'").fetchone()[0]
        rows = con.execute("""SELECT q.*,i.name,i.size,i.width,i.height,i.ext FROM quarantine_moves q
            JOIN images i ON i.id=q.image_id WHERE q.status='moved'
            ORDER BY q.moved_at DESC LIMIT ? OFFSET ?""", (page_size, (page - 1) * page_size)).fetchall()
        return {"total": total, "page": page, "page_size": page_size, "items": [dict(r) for r in rows]}
    finally:
        con.close()


@app.post("/api/cleanup/restore/{image_id}")
def cleanup_restore(image_id: int):
    if SCAN_STATE["running"] or HASH_STATE["running"] or SIMILARITY_STATE["running"] or VISUAL_STATE["running"] or METADATA_STATE["running"] or OUTFIT_STATE["running"]:
        raise HTTPException(409, "请等待后台任务结束后再恢复文件")
    con = db_connect()
    try:
        row = con.execute("""SELECT q.*,i.path AS current_path FROM quarantine_moves q
            JOIN images i ON i.id=q.image_id WHERE q.image_id=? AND q.status='moved'
            ORDER BY q.id DESC LIMIT 1""", (image_id,)).fetchone()
        if not row:
            raise HTTPException(404, "没有找到这张图片的隔离记录")
        original = Path(row["original_path"])
        quarantined = Path(row["quarantine_path"])
        if original.exists():
            raise HTTPException(409, f"原始位置已有同名文件，为避免覆盖已取消恢复：{original}")
        _move_verified(quarantined, original, row["sha256"])
        con.execute("UPDATE images SET path=?,status=? WHERE id=?",
                    (str(original), row["original_status"], image_id))
        con.execute("UPDATE quarantine_moves SET status='restored',restored_at=? WHERE id=?",
                    (time.time(), row["id"]))
        con.execute("UPDATE duplicate_clusters SET status='restored',updated_at=? WHERE id=?",
                    (time.time(), row["cluster_id"]))
        set_app_state(con, "cleanup_prepared_pair_count", "0")
        con.execute("DELETE FROM metadata_sessions")
        set_app_state(con, "metadata_ready", "0")
        set_app_state(con, "metadata_sessions_built", "0")
        con.execute("DELETE FROM visual_pairs")
        set_app_state(con, "visual_pairs_stale", "1")
        con.commit()
        return {"ok": True, "image_id": image_id, "restored_path": str(original)}
    finally:
        con.close()


@app.post("/api/groups")
def create_group(req: GroupCreateRequest):
    name = req.name.strip()
    if not name:
        raise HTTPException(400, "分组名称不能为空")
    image_ids = sorted(set(req.image_ids))
    con = db_connect()
    try:
        found = con.execute(f"SELECT COUNT(*) FROM images WHERE id IN ({','.join('?' for _ in image_ids)})", image_ids).fetchone()[0]
        if found != len(image_ids):
            raise HTTPException(400, "部分图片记录不存在，请刷新图片库")
        now = time.time()
        with DB_LOCK:
            cur = con.execute("INSERT INTO photo_groups(name,created_at,updated_at) VALUES(?,?,?)", (name, now, now))
            group_id = cur.lastrowid
            con.executemany("INSERT INTO photo_group_members(group_id,image_id,added_at) VALUES(?,?,?)",
                            [(group_id, image_id, now) for image_id in image_ids])
            con.commit()
        return {"ok": True, "id": group_id, "name": name, "count": len(image_ids)}
    finally:
        con.close()


@app.get("/api/groups")
def list_groups():
    con = db_connect()
    try:
        rows = con.execute("""SELECT g.id,g.name,g.note,g.created_at,g.updated_at,COUNT(m.image_id) AS count
            FROM photo_groups g LEFT JOIN photo_group_members m ON m.group_id=g.id
            WHERE NOT EXISTS (SELECT 1 FROM photo_group_merge_map mm WHERE mm.source_group_id=g.id)
            GROUP BY g.id ORDER BY g.updated_at DESC,g.id DESC""").fetchall()
        return {"items": [dict(r) for r in rows]}
    finally:
        con.close()


@app.get("/api/groups/{group_id}")
def get_group(group_id: int):
    con = db_connect()
    try:
        group = con.execute("SELECT * FROM photo_groups WHERE id=?", (group_id,)).fetchone()
        if not group:
            raise HTTPException(404, "套图分组不存在")
        merged = con.execute("SELECT target_group_id FROM photo_group_merge_map WHERE source_group_id=?", (group_id,)).fetchone()
        if merged:
            raise HTTPException(409, f"该套图组已合并到 #{merged['target_group_id']}，请打开合并后的主组")
        rows = con.execute("""SELECT i.* FROM images i JOIN photo_group_members m ON m.image_id=i.id
            WHERE m.group_id=? ORDER BY i.id""", (group_id,)).fetchall()
        return {"group": dict(group), "items": [image_to_dict(r) for r in rows]}
    finally:
        con.close()


@app.post("/api/groups/{group_id}/members")
def add_group_members(group_id: int, req: GroupMembersRequest):
    image_ids = sorted(set(req.image_ids))
    con = db_connect()
    try:
        if not con.execute("SELECT 1 FROM photo_groups WHERE id=?", (group_id,)).fetchone():
            raise HTTPException(404, "套图分组不存在")
        merged = con.execute("SELECT target_group_id FROM photo_group_merge_map WHERE source_group_id=?", (group_id,)).fetchone()
        if merged:
            raise HTTPException(409, f"该套图组已合并到 #{merged['target_group_id']}，不能继续编辑")
        found = con.execute(f"SELECT COUNT(*) FROM images WHERE id IN ({','.join('?' for _ in image_ids)})", image_ids).fetchone()[0]
        if found != len(image_ids):
            raise HTTPException(400, "部分图片记录不存在，请刷新图片库")
        now = time.time()
        with DB_LOCK:
            con.executemany("INSERT OR IGNORE INTO photo_group_members(group_id,image_id,added_at) VALUES(?,?,?)",
                            [(group_id, image_id, now) for image_id in image_ids])
            con.execute("UPDATE photo_groups SET updated_at=? WHERE id=?", (now, group_id))
            con.commit()
        return {"ok": True, "added": len(image_ids)}
    finally:
        con.close()


@app.delete("/api/groups/{group_id}/members/{image_id}")
def remove_group_member(group_id: int, image_id: int):
    con = db_connect()
    try:
        merged = con.execute("SELECT target_group_id FROM photo_group_merge_map WHERE source_group_id=?", (group_id,)).fetchone()
        if merged:
            raise HTTPException(409, f"该套图组已合并到 #{merged['target_group_id']}，不能继续编辑")
        with DB_LOCK:
            cur = con.execute("DELETE FROM photo_group_members WHERE group_id=? AND image_id=?", (group_id, image_id))
            con.execute("UPDATE photo_groups SET updated_at=? WHERE id=?", (time.time(), group_id))
            con.commit()
        return {"ok": True, "removed": cur.rowcount > 0}
    finally:
        con.close()


@app.delete("/api/groups/{group_id}")
def delete_group(group_id: int):
    con = db_connect()
    try:
        merged = con.execute("SELECT target_group_id FROM photo_group_merge_map WHERE source_group_id=?", (group_id,)).fetchone()
        if merged:
            raise HTTPException(409, f"该套图组已合并到 #{merged['target_group_id']}，不能直接删除")
        with DB_LOCK:
            cur = con.execute("DELETE FROM photo_groups WHERE id=?", (group_id,))
            con.commit()
        if cur.rowcount == 0:
            raise HTTPException(404, "套图分组不存在")
        return {"ok": True}
    finally:
        con.close()
