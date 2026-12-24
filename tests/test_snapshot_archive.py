import json
import sqlite3
import subprocess
from contextlib import nullcontext
from pathlib import Path

import pytest

from tools.case_study_studio import archive_snapshots as archive
from workflows._shared import case_study as bundles
from workflows._shared.snapshot_files import packed, receipt


def setup_run(tmp):
    root = tmp / "RUN-0001"
    trial = root / "drb2/trials/2"
    logs = trial / "agent/bcg"
    service = root / "graphs/abc"
    for folder in (logs, service):
        folder.mkdir(parents=True)
    db = sqlite3.connect(":memory:")
    db.executescript("""
        create table runs(id,status,source,managed);
        insert into runs values (1,'finished','studio/RUN-0001',1);
        create table run_retries(run_id);
    """)
    (root / "batch.json").write_text(
        json.dumps(
            dict(
                studio_run_number=root.name,
                status="finished",
                graph_stopped=True,
                finished_at="now",
                graph={"enabled": True},
            )
        )
    )
    graph = {
        "problem_id": "abc",
        "nodes": [{"id": 1, "belief": "Kept"}],
        "relations": [],
        "stream_turn_index": 1,
    }
    (service / "belief_graph.jsonl").write_text(json.dumps(graph) + "\n")
    (logs / "graph_snapshots.jsonl").write_text(
        json.dumps({"call": 1, "stream_turn_index": 1, "snapshot": graph}) + "\n"
    )
    (logs / "state.json").write_text(json.dumps({"problem_id": "abc", "snapshot": graph}))
    return root, trial, db


def test_archive_browser_evidence_and_restore(tmp_path):
    root, t, db = setup_run(tmp_path)
    before = bundles.export_case(t, graph_dir=root / "graphs").read_bytes()
    files = [p for pattern in archive.PATTERNS for p in root.glob(pattern)]
    old = {p: p.read_bytes() for p in files}
    assert archive.process(root, db, "archive")[0] == 2
    assert all(not p.exists() and packed(p).exists() for p in files)
    assert archive.process(root, db, "archive") == (0, 0, 0)
    bundle = bundles.export_case(t, graph_dir=root / "graphs")
    assert bundle.read_bytes() == before
    # Run the actual Studio graph view/ingestion code on regenerated archived evidence.
    subprocess.run(
        [
            "node",
            "--input-type=module",
            "-e",
            """
        import {gunzipSync} from 'node:zlib'; import {readFileSync} from 'node:fs';
        import {ingestFiles,graphViews} from './tools/case_study_studio/model.mjs';
        const files=JSON.parse(gunzipSync(readFileSync(process.argv[1]))).cases[0].files;
        const graph=graphViews(ingestFiles(files));
        if(!graph.full.length || !graph.turns.length) throw Error(JSON.stringify(Object.keys(graph)));
        """,
            str(bundle),
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    assert archive.process(root, db, "restore")[0] == 2
    assert all(p.read_bytes() == b and not packed(p).exists() for p, b in old.items())


def test_block_active_retry_and_corrupt_restore(tmp_path):
    root, t, db = setup_run(tmp_path)
    db.execute("insert into run_retries values(1)")
    assert archive.process(root, db, "archive") is None
    db.execute("delete from run_retries")
    db.commit()

    def reject():
        raise RuntimeError("active")

    p = t / "agent/bcg/graph_snapshots.jsonl"
    with pytest.raises(RuntimeError, match="active"):
        archive.convert(p, False, reject)
    assert p.is_file() and not packed(p).exists()
    archive.convert(p, False, nullcontext)
    data = json.loads(receipt(p).read_bytes())
    data["sha256"] = "bad"
    receipt(p).write_text(json.dumps(data))
    with pytest.raises(ValueError, match="checksum"):
        archive.convert(p, True, nullcontext)
    assert not p.exists() and packed(p).is_file()
