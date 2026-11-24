"""Shared run catalog, bounded job queue and independent reviewer storage.

Only server-selected result trees and launch profiles are addressable. Browser
requests cannot submit commands, credential values, or filesystem paths.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import sqlite3
import subprocess
import threading
from datetime import UTC, datetime
from pathlib import Path

from tools.case_study_studio.run_version import public_version

ROOT = Path(__file__).resolve().parents[2]
# The shared Studio exposes DeepResearch Bench II only. Keep archived files and
# database rows for other benchmarks intact; this is a catalog/launch filter.
DEFAULT_IDS = {"drb2": [
    "2", "5", "8", "9", "23", "27", "30", "37", "38", "49", "52", "58", "63", "64",
    "76", "77", "81", "87", "88", "93", "96", "98", "100", "101", "103", "105", "108",
    "110", "119", "120", "121", "128",
]}
MAX_TASKS = 32
TERMINAL = {"completed", "timeout", "agent_error", "worker_error", "empty_report",
            "score_error", "graph_fallback", "interrupted", "cancelled"}


class APIError(Exception):
    def __init__(self, status: int, message: str) -> None:
        self.status, self.message = status, message
        super().__init__(message)


def now() -> str:
    return datetime.now(UTC).isoformat()


def read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _read_batch(path: Path) -> dict:
    """Read both CLI model labels and Studio model records without rewriting a manifest."""
    batch = read_json(path)
    for key in ("agent", "graph", "tsg"):
        spec = batch.get(key)
        if not isinstance(spec, dict):
            batch[key] = {"model": spec.strip()} if isinstance(spec, str) else {}
    if not isinstance(batch.get("config"), dict):
        batch["config"] = {}
    return batch


def task_worker_limit(
    agent: dict,
    graph: dict | None,
    mode: str | None = None,
    tsg: dict | None = None,
) -> int:
    """Capacity for concurrent tasks, not concurrent local vLLM sequences."""
    if "max_workers_by_mode" in agent and mode is not None:
        limit = agent["max_workers_by_mode"].get(mode, agent["max_workers"])
    elif graph is None:
        limit = agent.get("max_workers_without_graph", agent["max_workers"])
    else:
        limit = agent["max_workers"]
    if graph is not None:
        limit = min(limit, graph["max_workers"])
    if tsg is not None:
        limit = min(limit, tsg["max_workers"])
    return limit


def safe_child(root: Path, *parts: str) -> Path:
    path = root.joinpath(*parts).resolve()
    if not path.is_relative_to(root.resolve()):
        raise APIError(400, "无效的结果路径")
    return path


def alive(pid: int | None, marker: str) -> bool:
    if not pid:
        return False
    try:
        command = Path(f"/proc/{int(pid)}/cmdline").read_bytes().replace(b"\0", b" ").decode()
        return marker in command
    except (OSError, ValueError):
        return False


class Control:
    def __init__(self, root: Path = ROOT, state: Path | None = None, *, schedule: bool = False) -> None:
        self.root = root.resolve()
        self.results = self.root / "results"
        self.state = (state or self.root / "runtime/case-study-studio").resolve()
        self.state.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.database = self.state / "studio.sqlite3"
        self.lock = threading.RLock()
        self.file_cache: dict = {}
        self.closed = threading.Event()
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE,
                    token_hash TEXT NOT NULL UNIQUE, created_at TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT UNIQUE,
                    title TEXT NOT NULL, owner TEXT, created_at TEXT NOT NULL,
                    config TEXT NOT NULL DEFAULT '{}', managed INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL, pid INTEGER, cancel INTEGER NOT NULL DEFAULT 0,
                    started_at TEXT, finished_at TEXT, error TEXT);
                CREATE TABLE IF NOT EXISTS reviews (
                    run_id INTEGER NOT NULL REFERENCES runs(id), benchmark TEXT NOT NULL,
                    task_id TEXT NOT NULL, user_id TEXT NOT NULL REFERENCES users(id),
                    revision INTEGER NOT NULL, annotation TEXT NOT NULL,
                    evidence_sha TEXT NOT NULL, updated_at TEXT NOT NULL,
                    PRIMARY KEY (run_id, benchmark, task_id, user_id));
            """)
        self.database.chmod(0o600)
        from tools.case_study_studio.review_queue import AIReviews
        from tools.case_study_studio.run_summary_queue import RunSummaries
        self.ai_reviews = AIReviews(self)
        self.run_summaries = RunSummaries(self)
        self.scan()
        if schedule:
            threading.Thread(target=self._schedule, daemon=True, name="studio-queue").start()

    def connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db

    @staticmethod
    def label(run_id: int) -> str:
        return f"RUN-{run_id:04d}"

    def register(self, name: object) -> dict:
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 40 or any(ord(c) < 32 for c in name):
            raise APIError(400, "昵称需要 1–40 个字符")
        token = secrets.token_urlsafe(32)
        user = {"id": secrets.token_hex(12), "name": name.strip()}
        try:
            with self.connect() as db:
                db.execute("INSERT INTO users VALUES (?,?,?,?)", (
                    user["id"], user["name"], hashlib.sha256(token.encode()).hexdigest(), now()))
        except sqlite3.IntegrityError:
            raise APIError(409, "这个昵称已经注册，请使用个人身份码恢复，或换一个昵称") from None
        return {"user": user, "token": token}

    def authenticate(self, token: str) -> dict:
        if not isinstance(token, str) or not 20 <= len(token) <= 128:
            raise APIError(401, "请先填写标注昵称，或使用个人身份码登录")
        with self.connect() as db:
            row = db.execute("SELECT id,name FROM users WHERE token_hash=?",
                             (hashlib.sha256(token.encode()).hexdigest(),)).fetchone()
        if not row:
            raise APIError(401, "个人身份码无效，请重新登录")
        return dict(row)

    def profiles(self) -> dict:
        return {
            "qwen35-9b": {"label": "Qwen3.5-9B · 本机 vLLM · Thinking 开启",
                "agent": "Qwen3.5-9B", "max_workers": 2, "max_workers_without_graph": 1, "default_workers": 1,
                "source": "tools/case_study_studio/profiles/qwen35-9b.yaml"},
            "gpt6-luna": {"label": "GPT-6-Luna · LiteLLM · low",
                "agent": "gpt-6-luna", "max_workers": 6,
                "source": "tools/case_study_studio/profiles/gpt6-luna.yaml"},
        }

    def settings(self) -> dict:
        from benchmarks.public.reports.clm import installation

        clm = installation()
        return {"shared": True, "profiles": [
            {"id": key, **{k: v for k, v in value.items() if k != "source"}}
            for key, value in self.profiles().items()
            if safe_child(self.root, value["source"]).is_file()],
            "default_tasks": DEFAULT_IDS, "context_modes": ["bcg", "bcg_no_retrieval", "bcg_compaction", "default", "clm"],
            "default_context_mode": "bcg_compaction",
            "default_compaction_turns": 5,
            "compaction_retention_modes": ["recent", "all"],
            "compaction_task_state_filter_supported": True,
            "default_compaction_task_state_hops": 2,
            "clm": {"available": clm["available"], "reason": clm["reason"]},
            "task_state_supported": True,
            "task_state_organizer_supported": True,
            "graph_model": "gpt-6-luna", "graph_effort": "none",
            "default_graph_profile": "gpt6-luna",
            "default_tsg_profile": "gpt6-luna",
            "graph_classifications": ["graph_model", "decision_model"],
            "graph_profiles": [{"id": key, **{k: v for k, v in value.items()
                                if k not in {"base_url", "api_key_env"}}}
                               for key, value in self.graph_profiles().items()],
            "tsg_profiles": [{"id": key, **{k: v for k, v in value.items()
                              if k not in {"base_url", "api_key_env"}}}
                             for key, value in self.graph_profiles().items()],
            "max_tasks": MAX_TASKS, "poll_seconds": 3, "launch_requires_admin": False,
            "task_catalog": {"drb2": self.task_catalog()}}

    @staticmethod
    def graph_profiles() -> dict:
        """Server-owned model routes; independent of the selected Agent model."""
        return {
            "gpt6-luna": {"label": "GPT-6-Luna · LiteLLM · Thinking 关闭",
                "model": "gpt-6-luna", "provider": "litellm", "max_workers": 6,
                "reasoning_effort": "none", "thinking": False,
                "max_tokens": 8192, "request_timeout": 180,
                "base_url": "https://litellm.mybigai.ac.cn/", "api_key_env": "LITELLM_OPENAI_API_KEY"},
            "qwen35-9b": {"label": "Qwen3.5-9B · 本机 vLLM · Thinking 开启",
                "model": "Qwen3.5-9B", "provider": "vllm", "max_workers": 1,
                # Qwen uses an on/off template switch, not a calibrated effort level.
                "reasoning_effort": "low", "thinking": True,
                "max_tokens": 16384, "request_timeout": 600,
                "base_url": "http://127.0.0.1:8001/v1", "api_key_env": "BCG_LOCAL_GRAPH_API_KEY"},
        }

    def task_catalog(self) -> dict:
        """Expose IDs and task previews only, never rubrics or blocked sources."""
        from dotenv import dotenv_values

        from benchmarks.public.reports import drb2

        configured = (os.environ.get("FRONTIER_AGENT_DATASETS_DIR")
                      or dotenv_values(self.root / ".env").get("FRONTIER_AGENT_DATASETS_DIR"))
        data_root = Path(configured).expanduser() if configured else self.root / "benchmarks/public/datasets"
        if not data_root.is_absolute():
            data_root = self.root / data_root
        try:
            source = drb2.find_tasks_file(data_root)
            stat = source.stat()
            stamp = (str(source.resolve()), stat.st_mtime_ns, stat.st_size)
            with self.lock:
                cached = self.file_cache.get("drb2-task-catalog")
                if cached and cached["stamp"] == stamp:
                    return cached["catalog"]
                tasks = drb2.load_tasks(data_root, data_file=source)
                catalog = {"available": True, "tasks": [
                    {"id": task.task_id, "preview": " ".join(task.question.split())[:180],
                     "language": task.metadata.get("language", ""), "theme": task.metadata.get("theme", "")}
                    for task in sorted(tasks, key=lambda task: int(task.task_id))]}
                self.file_cache["drb2-task-catalog"] = {"stamp": stamp, "catalog": catalog}
                return catalog
        except (OSError, ValueError):
            return {"available": False, "tasks": []}

    def scan(self) -> None:
        candidates = []
        for path in self.results.glob("*/batch.json"):
            if path.parent.name.startswith(".") or path.is_symlink() or not path.resolve().is_relative_to(self.results.resolve()):
                continue
            if not any((path.parent / name / "run.json").is_file() for name in DEFAULT_IDS):
                continue
            data = _read_batch(path)
            candidates.append((str(data.get("started_at") or ""), path.parent, data["agent"].get("model") or "历史实验"))
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            for created, folder, model in sorted(candidates):
                # Deletion may have completed while scan was waiting for the DB.
                if not (folder / "batch.json").is_file():
                    continue
                source = str(folder.relative_to(self.results))
                # INSERT OR IGNORE advances SQLite AUTOINCREMENT even on duplicates.
                # Polling must not consume run numbers.
                if db.execute("SELECT 1 FROM runs WHERE source=?", (source,)).fetchone():
                    continue
                title = f"{model} · Deep Research · {created[:10]}"
                db.execute("INSERT INTO runs(source,title,created_at,status) VALUES (?,?,?,?)",
                    (source, title, created or now(), "external"))

    def row(self, run_id: int) -> dict:
        with self.connect() as db:
            row = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        if row is None:
            raise APIError(404, "找不到这个运行编号")
        return dict(row)

    def directory(self, row: dict) -> Path:
        return safe_child(self.results, row["source"])

    def _read_progress(self, path: Path, kind: str) -> dict:
        """Incremental JSONL counters; incomplete final lines are read next poll."""
        with self.lock:
            try:
                stat = path.stat()
            except OSError:
                return {}
            key = str(path)
            item = self.file_cache.get(key)
            if not item or item["inode"] != stat.st_ino or stat.st_size < item["offset"]:
                item = {"inode": stat.st_ino, "offset": 0, "calls": 0, "turn": 0,
                        "input": 0, "output": 0, "searches": 0, "fetches": 0, "blocked": 0}
            with path.open("rb") as handle:
                handle.seek(item["offset"])
                while True:
                    line = handle.readline()
                    if not line or not line.endswith(b"\n"):
                        break
                    item["offset"] = handle.tell()
                    try:
                        event = json.loads(line)
                    except (ValueError, UnicodeError):
                        continue
                    if kind == "trace" and event.get("t") == "llm":
                        item["calls"] += 1
                        item["turn"] = event.get("turn", 0)
                        usage = event.get("usage") or {}
                        item["input"] += usage.get("prompt_tokens", 0) or 0
                        item["output"] += usage.get("completion_tokens", 0) or 0
                        item["updated"] = event.get("ts")
                    elif kind == "tools":
                        if event.get("tool") == "web_search":
                            queries = (event.get("args") or {}).get("q")
                            item["searches"] += len(queries) if isinstance(queries, list) else 1
                        item["fetches"] += event.get("tool") == "web_fetch"
                        item["blocked"] += str(event.get("result", "")).startswith("[BLOCKED]")
                    elif kind == "graph":
                        item["graph_usage"] = (event.get("graph_usage_cumulative") or {}).get("llm_totals", {})
                        item["graph_chars"] = event.get("graph_chars", 0)
            self.file_cache[key] = item
            return dict(item)

    def detail(self, run_id: int, user: dict | None = None) -> dict:
        row = self.row(run_id)
        root = self.directory(row)
        batch = _read_batch(root / "batch.json")
        config = json.loads(row["config"])
        recorded = {**config, **batch["config"]}
        mode = config.get("mode", batch.get("mode", "bcg"))
        ai_reviews = self.ai_reviews.statuses(run_id)
        status = row["status"] if row["managed"] else batch.get("status", "unknown")
        if not row["managed"] and status in {"running", "starting"} and not alive(batch.get("runner_pid"), str(root)):
            status = "interrupted"
        with self.connect() as db:
            reviews = [dict(x) for x in db.execute(
                "SELECT r.benchmark,r.task_id,r.user_id,r.revision,r.annotation,r.updated_at,u.name "
                "FROM reviews r JOIN users u ON u.id=r.user_id WHERE r.run_id=?", (run_id,))]
            summary_statuses = [x[0] for x in db.execute("SELECT status FROM run_summaries WHERE run_id=?", (run_id,))]
        from tools.case_study_studio.run_deletion import blocked_reason
        deletion_reason = blocked_reason(status, [x["status"] for x in ai_reviews.values()], summary_statuses)
        tasks = []
        for benchmark in DEFAULT_IDS:
            run = read_json(root / benchmark / "run.json")
            if not row["managed"]:
                # CLI runs can store these directly in batch.json or the benchmark run.json.
                for key in ("compaction_turns", "compaction_task_state_filter", "compaction_task_state_hops", "task_state"):
                    runner_key = "task_state_enabled" if key == "task_state" else key
                    if key in batch or runner_key in run:
                        recorded.setdefault(key, batch.get(key, run.get(runner_key)))
            ids = run.get("task_ids", config.get("tasks", {}).get(benchmark, []))
            for task_id in ids:
                if not isinstance(task_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", task_id):
                    continue
                trial = safe_child(root, benchmark, "trials", task_id)
                result = read_json(trial / "result.json")
                score_path = trial / "judge/drb2_rubric.json"
                trace = self._read_progress(trial / "agent/trajectories/react_agent.jsonl", "trace")
                tool = self._read_progress(trial / "tools.jsonl", "tools")
                graph = self._read_progress(trial / "agent/bcg/requests.jsonl", "graph")
                task_status = result.get("status") or ("running" if trace else "queued")
                if not result and status not in {"running", "starting", "queued"}:
                    task_status = "interrupted" if trace else "not_run"
                usage = result.get("usage") or {}
                agent_usage = usage.get("agent") or {
                    "input_tokens": trace.get("input", 0), "output_tokens": trace.get("output", 0),
                    "total_tokens": trace.get("input", 0) + trace.get("output", 0)}
                graph_usage = usage.get("graph") or graph.get("graph_usage", {})
                if mode in {"default", "clm"} and not graph_usage:
                    graph_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
                task_reviews = [{"name": x["name"], "user_id": x["user_id"],
                    "status": json.loads(x["annotation"]).get("status", "draft"),
                    "mine": bool(user and x["user_id"] == user["id"]), "updated_at": x["updated_at"]}
                    for x in reviews if x["benchmark"] == benchmark and x["task_id"] == task_id]
                tasks.append({"benchmark": benchmark, "id": task_id, "status": task_status,
                    "clm_recording": f"{self.label(run_id)}-task-{task_id}" if mode == "clm" and (trial / "clm/summary.json").is_file() else None,
                    "calls": trace.get("calls", usage.get("agent_model_calls", 0)),
                    "turn": trace.get("turn", 0), "updated": trace.get("updated"),
                    "searches": tool.get("searches", 0), "fetches": tool.get("fetches", 0),
                    "blocked": tool.get("blocked", 0), "duration": result.get("duration_seconds"),
                    "agent_tokens": agent_usage.get("total_tokens"),
                    "graph_tokens": graph_usage.get("total_tokens"),
                    "graph_input": graph_usage.get("input_tokens"), "graph_output": graph_usage.get("output_tokens"),
                    "official_score": result.get("official_score"),
                    "rubric_scores": result.get("rubric_scores"),
                    "scoring_status": result.get("scoring_status", "official_pending"),
                    "score_details_available": score_path.is_file() and score_path.resolve().is_relative_to(trial),
                    "agent_input": agent_usage.get("input_tokens"), "agent_output": agent_usage.get("output_tokens"),
                    "report": (trial / "report.md").is_file() and (trial / "report.md").stat().st_size > 0,
                    "viewable": task_status in TERMINAL and bool(trace), "reviews": task_reviews,
                    "ai_review": ai_reviews.get((benchmark, task_id), {"status": "not_started"}),
                    "annotatable": task_status == "completed"})
        ended = sum(t["status"] in TERMINAL for t in tasks)
        ts_filter = bool(recorded.get("compaction_task_state_filter")) if mode == "bcg_compaction" else None
        yaml_org: dict = {}
        graph_yaml_path = root / "graph.yaml"
        if mode in {"bcg", "bcg_no_retrieval", "bcg_compaction"} and graph_yaml_path.is_file():
            try:
                stat = graph_yaml_path.stat()
                cache_key = f"graph-yaml:{graph_yaml_path}"
                cached_yaml = self.file_cache.get(cache_key)
                if not cached_yaml or cached_yaml["mtime"] != stat.st_mtime_ns or cached_yaml["size"] != stat.st_size:
                    import yaml

                    parsed = yaml.safe_load(graph_yaml_path.read_text(encoding="utf-8")) or {}
                    ts_cfg = (parsed.get("pipeline") or {}).get("task_state") or {}
                    org_cfg = ts_cfg.get("organizer") if isinstance(ts_cfg, dict) else None
                    graph_model_cfg = (parsed.get("models") or {}).get("graph") or {}
                    cached_yaml = {
                        "mtime": stat.st_mtime_ns,
                        "size": stat.st_size,
                        "task_state": ts_cfg.get("enabled") if isinstance(ts_cfg, dict) else None,
                        "organizer": org_cfg if isinstance(org_cfg, dict) else {},
                        "graph_model": graph_model_cfg.get("model") if isinstance(graph_model_cfg, dict) else None,
                    }
                    self.file_cache[cache_key] = cached_yaml
                yaml_org = cached_yaml["organizer"]
                if cached_yaml.get("task_state") is not None:
                    recorded.setdefault("task_state", bool(cached_yaml["task_state"]))
            except OSError:
                yaml_org = {}
        tsg_enabled = (
            bool(recorded.get("task_state_organizer") or batch["tsg"].get("model") or yaml_org.get("enabled"))
            and mode in {"bcg", "bcg_no_retrieval", "bcg_compaction"}
        )
        tsg_model = (
            batch["tsg"].get("model")
            or config.get("tsg_model")
            or yaml_org.get("model")
            or batch["graph"].get("model")
            or config.get("graph_model")
            or "gpt-6-luna"
        ) if tsg_enabled else None
        return {"id": run_id, "number": self.label(run_id), "title": row["title"], "status": status,
            "mode": mode,
            "compaction_turns": recorded.get("compaction_turns", 5) if mode == "bcg_compaction" else None,
            "compaction_task_state_filter": ts_filter,
            "compaction_task_state_hops": recorded.get("compaction_task_state_hops", 2) if ts_filter else None,
            "task_state": bool(recorded.get("task_state", False)),
            "task_state_organizer": tsg_enabled,
            "tsg_interval_turns": int(yaml_org.get("interval_turns") or 4) if tsg_enabled else None,
            "graph_classification": (batch["graph"].get("classification") or config.get("graph_classification", "graph_model"))
                                    if mode in {"bcg", "bcg_no_retrieval", "bcg_compaction"} else None,
            "classifier_model": batch["graph"].get("classifier_model"),
            "code_version": public_version(batch.get("code_version")),
            "managed": bool(row["managed"]), "created_at": row["created_at"],
            "started_at": row["started_at"] or batch.get("started_at"),
            "finished_at": row["finished_at"] or batch.get("finished_at"),
            "agent": batch["agent"].get("model") or config.get("agent_model", ""),
            "graph": (batch["graph"].get("model") or config.get("graph_model")
                      or "gpt-6-luna") if mode in {"bcg", "bcg_no_retrieval", "bcg_compaction"} else None,
            "tsg": tsg_model,
            "workers": batch.get("workers") or config.get("workers"),
            "timeout": recorded.get("timeout"),
            "max_turns": recorded.get("max_turns"),
            "search_calls": recorded.get("search_calls"),
            "fetch_calls": recorded.get("fetch_calls"),
            "phase": batch.get("phase"),
            "judge": batch.get("judge", {"enabled": bool(config.get("judge_reports"))}),
            "owner": row["owner"], "error": row["error"], "cancel_requested": bool(row["cancel"]),
            "can_delete": not deletion_reason, "delete_blocked_reason": deletion_reason,
            "tasks": tasks, "total": len(tasks), "ended": ended,
            "reports": sum(t["report"] for t in tasks),
            "failed": sum(t["status"] in TERMINAL and t["status"] != "completed" for t in tasks),
            "annotation_count": sum(len(t["reviews"]) for t in tasks)}

    def list_runs(self, user: dict) -> list[dict]:
        self.scan()
        with self.connect() as db:
            ids = [x[0] for x in db.execute("SELECT id FROM runs ORDER BY id DESC")]
        # Previously registered DRBench-only runs keep their IDs and annotations
        # in the database, but no longer appear as empty runs in the Studio.
        runs = []
        for run_id in ids:
            try:
                item = self.detail(run_id, user)
            except APIError as exc:
                if exc.status == 404:  # Deleted by another viewer during polling.
                    continue
                raise
            if item["tasks"]:
                runs.append({k: v for k, v in item.items() if k != "tasks"})
        return runs

    def delete_run(self, run_id: int, user: dict, confirmation: object) -> dict:
        from tools.case_study_studio.run_deletion import delete_run
        return delete_run(self, run_id, user, confirmation)

    def task(self, run_id: int, benchmark: str, task_id: str) -> tuple[Path, dict]:
        item = next((x for x in self.detail(run_id)["tasks"]
                     if x["benchmark"] == benchmark and x["id"] == task_id), None)
        if not item:
            raise APIError(404, "该运行中没有这个任务")
        return safe_child(self.directory(self.row(run_id)), benchmark, "trials", task_id), item

    def annotation_task(self, run_id: int, benchmark: str, task_id: str) -> tuple[Path, dict]:
        trial, task = self.task(run_id, benchmark, task_id)
        if not task["annotatable"]:
            raise APIError(409, "仅正常完成的任务可以标注")
        return trial, task

    def score_details(self, run_id: int, benchmark: str, task_id: str) -> dict:
        """Read saved rubric explanations on demand; never calls or reruns Judge."""
        trial, _ = self.task(run_id, benchmark, task_id)
        path = safe_child(trial, "judge", "drb2_rubric.json")
        if not path.is_file():
            raise APIError(404, "该任务尚无评分详情")
        record = read_json(path)
        if (record.get("benchmark") != "deepresearch_bench_ii"
                or str(record.get("task_id")) != task_id):
            raise APIError(409, "评分记录与当前任务不匹配")
        if record.get("status") not in {"scored", "judge_error"}:
            raise APIError(409, "评分记录尚未完整生成")
        result = record.get("result") or {}
        scores = record.get("scores") or {}
        dimensions = []
        for key, label, score_key in (
            ("info_recall", "信息召回", "inforecall"),
            ("analysis", "分析", "analysis"),
            ("presentation", "表达呈现", "presentation"),
        ):
            items = []
            for criterion, detail in (result.get("scores") or {}).get(key, {}).items():
                items.append({
                    "criterion": criterion,
                    **{field: detail.get(field) for field in ("score", "reason", "evidence")},
                })
            dimensions.append({"id": key, "label": label, "score": scores.get(score_key), "items": items})
        # Do not expose arbitrary Judge configuration, prompt/response journals,
        # server paths or credentials through the browser endpoint.
        judge = record.get("judge") or {}
        return {
            "run": self.label(run_id), "benchmark": benchmark, "task_id": task_id,
            "status": record["status"], "score": scores.get("total"),
            "model": judge.get("model"), "reasoning_effort": judge.get("reasoning_effort"),
            "judged_at": record.get("judged_at"), "duration_seconds": record.get("duration_seconds"),
            "dimensions": dimensions,
        }

    def evidence(self, run_id: int, benchmark: str, task_id: str) -> tuple[Path, str]:
        trial, task = self.annotation_task(run_id, benchmark, task_id)
        return self._freeze_evidence(run_id, benchmark, task_id, trial, task)

    def records(self, run_id: int, benchmark: str, task_id: str) -> tuple[Path, str]:
        """Read saved terminal-task records without granting annotation access."""
        trial, task = self.task(run_id, benchmark, task_id)
        if not task["viewable"]:
            raise APIError(409, "该任务尚无可浏览的已结束记录")
        return self._freeze_evidence(run_id, benchmark, task_id, trial, task)

    def _freeze_evidence(self, run_id: int, benchmark: str, task_id: str,
                         trial: Path, task: dict) -> tuple[Path, str]:
        # Freeze one evidence revision for all reviewers. Never rewrite cited records.
        target = safe_child(self.state, "evidence", str(run_id), benchmark, task_id + ".json.gz")
        with self.lock:
            self.row(run_id)  # Do not recreate evidence after a concurrent deletion.
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                original = trial / "case-study.json.gz"
                if original.is_file() and not original.is_symlink():
                    # Generated bundles are already bounded, structured and redacted.
                    from workflows._shared.case_study import read_bundle
                    read_bundle(original)
                    temporary = target.with_suffix(".tmp")
                    temporary.write_bytes(original.read_bytes())
                    temporary.chmod(0o600)
                    temporary.replace(target)
                else:
                    from workflows._shared.case_study import export_case
                    root = self.directory(self.row(run_id))
                    source = read_json(root / benchmark / "_cases" / (task_id + ".json"))
                    export_case(trial, output=target, metadata={
                        "question": source.get("question", ""), "task_id": task_id,
                        "benchmark": "deepresearch_bench_ii" if benchmark == "drb2" else benchmark,
                        "status": task["status"],
                        "mode": self.detail(run_id)["mode"],
                    },
                                graph_dir=root / "graphs")
            digest_path = target.with_suffix(".sha256")
            if not digest_path.exists():
                digest_path.write_text(hashlib.sha256(target.read_bytes()).hexdigest())
            digest = digest_path.read_text().strip()
        return target, digest

    def evidence_preview(self, run_id: int, benchmark: str, task_id: str) -> tuple[Path, str]:
        from tools.case_study_studio.evidence_preview import preview_bundle
        source, digest = self.evidence(run_id, benchmark, task_id)
        return preview_bundle(source, digest), digest

    def records_preview(self, run_id: int, benchmark: str, task_id: str) -> tuple[Path, str]:
        from tools.case_study_studio.evidence_preview import preview_bundle
        source, digest = self.records(run_id, benchmark, task_id)
        return preview_bundle(source, digest), digest

    def review(self, run_id: int, benchmark: str, task_id: str, user: dict) -> dict:
        self.annotation_task(run_id, benchmark, task_id)
        with self.connect() as db:
            row = db.execute("SELECT revision,annotation,evidence_sha,updated_at FROM reviews "
                "WHERE run_id=? AND benchmark=? AND task_id=? AND user_id=?",
                (run_id, benchmark, task_id, user["id"])).fetchone()
        return ({**dict(row), "annotation": json.loads(row["annotation"])} if row else
                {"revision": 0, "annotation": None})

    def save_review(self, run_id: int, benchmark: str, task_id: str, user: dict, data: dict) -> dict:
        annotation = data.get("annotation")
        revision = data.get("revision")
        if (not isinstance(annotation, dict) or type(revision) is not int or revision < 0
                or annotation.get("status") not in {"draft", "reviewed"}
                or not isinstance(annotation.get("events"), list)
                or not isinstance(annotation.get("dimensions"), dict)
                or not isinstance(annotation.get("conclusion"), dict)):
            raise APIError(400, "标注数据格式不正确")
        _, digest = self.evidence(run_id, benchmark, task_id)
        if data.get("evidence_sha") != digest:
            raise APIError(409, "证据版本不同，请重新打开该 Case")
        annotation = {**annotation, "reviewer": user["name"]}
        text = json.dumps(annotation, ensure_ascii=False)
        if len(text.encode()) > 1024 * 1024:
            raise APIError(413, "单份标注不能超过 1 MiB")
        stamp = now()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            old = db.execute("SELECT revision FROM reviews WHERE run_id=? AND benchmark=? AND task_id=? AND user_id=?",
                             (run_id, benchmark, task_id, user["id"])).fetchone()
            if (old["revision"] if old else 0) != revision:
                raise APIError(409, "另一页面已更新这份标注。请先导出当前草稿备份，再刷新加载服务器版本")
            db.execute("INSERT INTO reviews VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(run_id,benchmark,task_id,user_id) "
                       "DO UPDATE SET revision=excluded.revision,annotation=excluded.annotation,evidence_sha=excluded.evidence_sha,updated_at=excluded.updated_at",
                       (run_id, benchmark, task_id, user["id"], revision + 1, text, digest, stamp))
        return {"revision": revision + 1, "updated_at": stamp}

    def create_run(self, data: dict, user: dict) -> dict:
        mode = data.get("mode", "bcg")
        if mode not in ("bcg", "bcg_no_retrieval", "bcg_compaction", "default", "clm"):
            raise APIError(400, "请选择 BCG、BCG Compaction、Default 或 CLM 模式")
        task_state = data.get("task_state", False)
        if type(task_state) is not bool or (mode in {"default", "clm"} and task_state):
            raise APIError(400, "任务状态维护仅适用于 BCG 模式，开关必须是布尔值")
        if mode in {"bcg", "bcg_compaction"}:
            task_state = True
        if mode == "clm":
            from benchmarks.public.reports.clm import installation

            dependency = installation()
            if not dependency["available"]:
                raise APIError(400, dependency["reason"])
        profile_id = data.get("profile")
        profile = self.profiles().get(profile_id) if isinstance(profile_id, str) else None
        if not profile or not safe_child(self.root, profile["source"]).is_file():
            raise APIError(400, "请选择服务器已配置的 Agent 模型")
        graph_profile_id = data.get("graph_profile", "gpt6-luna")
        graph_profile = None
        classification = data.get("graph_classification", "graph_model")
        if classification not in ("graph_model", "decision_model"):
            raise APIError(400, "未知的建图分类方案")
        if mode in ("default", "clm") and classification != "graph_model":
            raise APIError(400, "只有建图模式能启用 Decision Model 分类")
        if mode in {"bcg", "bcg_no_retrieval", "bcg_compaction"}:
            graph_profile = self.graph_profiles().get(graph_profile_id) if isinstance(graph_profile_id, str) else None
            if not graph_profile:
                raise APIError(400, "请选择服务器已配置的 BCG 建图模型")
        task_state_organizer = data.get("task_state_organizer", False)
        if type(task_state_organizer) is not bool:
            raise APIError(400, "TSG 编排开关必须是布尔值")
        if task_state_organizer and (mode in {"default", "clm"} or not task_state):
            raise APIError(400, "TSG 模型编排仅适用于开启全局任务状态的 BCG 模式")
        if task_state_organizer and classification == "decision_model":
            raise APIError(400, "Decision Model 对照组不启用 TSG 模型编排")
        tsg_profile_id = data.get("tsg_profile", "gpt6-luna")
        tsg_profile = None
        if task_state_organizer:
            tsg_profile = self.graph_profiles().get(tsg_profile_id) if isinstance(tsg_profile_id, str) else None
            if not tsg_profile:
                raise APIError(400, "请选择服务器已配置的 TSG 模型")
        title = data.get("title", "")
        if not isinstance(title, str) or not 1 <= len(title.strip()) <= 100:
            raise APIError(400, "填写 1–100 字的测试名称")
        max_workers = task_worker_limit(profile, graph_profile, mode, tsg_profile)
        workers = data.get("workers", min(profile.get("default_workers", 2), max_workers))
        if type(workers) is not int or not 1 <= workers <= max_workers:
            raise APIError(400, f"当前 Agent / BCG / TSG 模型组合的并发范围为 1–{max_workers}")
        tasks = data.get("tasks")
        if not isinstance(tasks, dict) or not tasks or set(tasks) - set(DEFAULT_IDS):
            raise APIError(400, "仅支持 DeepResearch Bench II，请填写该 Benchmark 的 task ID")
        for ids in tasks.values():
            if (not isinstance(ids, list) or not ids
                    or any(not isinstance(i, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", i) for i in ids)
                    or len(ids) != len(set(ids))):
                raise APIError(400, "task ID 格式错误或包含重复项")
        if sum(map(len, tasks.values())) > MAX_TASKS:
            raise APIError(400, f"单次最多启动 {MAX_TASKS} 个任务")
        catalog = self.task_catalog()
        if catalog["available"]:
            available = {task["id"] for task in catalog["tasks"]}
            if missing := [task_id for task_id in tasks.get("drb2", []) if task_id not in available]:
                raise APIError(400, "题库中没有这些题号：" + ", ".join(missing))
        config = {"profile": data["profile"], "agent_model": profile["agent"],
                  "mode": mode, "task_state": task_state, "tasks": tasks, "workers": workers,
                  "pipeline": "clm" if mode == "clm" else "stateful-react-agent", "judge_reports": True}
        ts_filter = data.get("compaction_task_state_filter", False)
        if type(ts_filter) is not bool:
            raise APIError(400, "按 Task State 筛选压缩节点开关必须是布尔值")
        if mode != "bcg_compaction" and ts_filter:
            raise APIError(400, "按 Task State 筛选压缩节点仅适用于 BCG Compaction 模式")
        if mode == "bcg_compaction":
            count = data.get("compaction_turns", 5)
            if count != "all" and (type(count) is not int or not 1 <= count <= 300):
                raise APIError(400, "压缩交互保留轮数应为 1–300 的整数，或 all（全部轮次）")
            config["compaction_turns"] = count
            config["compaction_task_state_filter"] = ts_filter
            ts_hops = data.get("compaction_task_state_hops", 2)
            if type(ts_hops) is not int or not 0 <= ts_hops <= 10:
                raise APIError(400, "Task State 筛选跳数应为 0–10 的整数")
            if ts_filter or "compaction_task_state_hops" in data:
                config["compaction_task_state_hops"] = ts_hops
        if graph_profile:
            config.update(graph_profile=graph_profile_id, graph_model=graph_profile["model"], graph_classification=classification)
        if tsg_profile:
            config.update(task_state_organizer=True, tsg_profile=tsg_profile_id, tsg_model=tsg_profile["model"])
        for key, default, minimum, maximum in (("timeout", 3600, 60, 14400),
                ("max_turns", 200, 1, 300), ("search_calls", 50, 0, 2000), ("fetch_calls", 50, 0, 2000)):
            value = data.get(key, default)
            if type(value) is not int or not minimum <= value <= maximum:
                raise APIError(400, f"{key} 的范围为 {minimum}–{maximum}")
            config[key] = value
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT count(*) FROM runs WHERE managed=1 AND status IN ('queued','starting','running')").fetchone()[0] >= 5:
                raise APIError(409, "最多保留 5 个待运行或运行中的批次")
            cursor = db.execute("INSERT INTO runs(title,owner,created_at,config,managed,status) VALUES (?,?,?,?,1,'queued')",
                                (title.strip(), user["id"], now(), json.dumps(config)))
            run_id = cursor.lastrowid
            assert run_id is not None
            db.execute("UPDATE runs SET source=? WHERE id=?", (f"studio/{self.label(run_id)}", run_id))
        return self.detail(run_id, user)

    def cancel_run(self, run_id: int, user: dict) -> dict:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            if row is None:
                raise APIError(404, "找不到这个运行编号")
            if not row["managed"] or row["status"] not in {"queued", "starting", "running"}:
                raise APIError(409, "这次运行已结束，或不是由页面启动")
            db.execute("UPDATE runs SET cancel=1,status=?,finished_at=? WHERE id=?",
                       ("cancelled" if row["status"] == "queued" else row["status"],
                        now() if row["status"] == "queued" else None, run_id))
        return self.detail(run_id, user)

    def _schedule(self) -> None:
        while not self.closed.wait(2):
            for tick in (self.tick, self.ai_reviews.tick, self.run_summaries.tick):
                try:
                    tick()
                except Exception:
                    # Do not expose exception strings containing configuration or secrets.
                    import logging
                    logging.getLogger(__name__).error("Studio queue tick failed; retrying")

    def tick(self) -> None:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            active = db.execute("SELECT * FROM runs WHERE managed=1 AND status IN ('starting','running')").fetchall()
            for row in active:
                if alive(row["pid"], "case_study_studio/run_job.py"):
                    return
                db.execute("UPDATE runs SET status='interrupted',finished_at=?,error=? WHERE id=?",
                           (now(), "运行进程已退出；保留已有记录，未自动重跑", row["id"]))
            row = db.execute("SELECT * FROM runs WHERE managed=1 AND status='queued' ORDER BY id LIMIT 1").fetchone()
            if not row:
                return
            root = self.directory(dict(row))
            root.mkdir(parents=True, exist_ok=True, mode=0o700)
            with (root / "launcher.log").open("ab") as stream:
                proc = subprocess.Popen([str(self.root / ".venv/bin/python"),
                    str(self.root / "tools/case_study_studio/run_job.py"), "--root", str(self.root),
                    "--state", str(self.state), "--run-id", str(row["id"])], cwd=self.root,
                    stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            db.execute("UPDATE runs SET status='starting',pid=?,started_at=? WHERE id=?", (proc.pid, now(), row["id"]))
