import http.client
import io
import json
import threading
import zipfile
from pathlib import Path
from urllib.parse import urlencode

import pytest

from tools.case_study_studio.case_download import download
from tools.case_study_studio.control import APIError
from tools.case_study_studio.serve import Handler, StudioHTTPServer
from tools.case_study_studio.tests.test_control import build_fixture
from workflows._shared.case_study import export_case


def test_run_page_permits_same_origin_native_downloads() -> None:
    html = (Path(__file__).resolve().parents[1] / "runs.html").read_text()
    assert "form-action 'self'" in html
    # Chrome sends Origin: null for a native POST under the global no-referrer
    # policy; the run page keeps it for same-origin requests only.
    assert '<meta name="referrer" content="same-origin">' in html


def test_download_only_on_request_and_current_cases(tmp_path: Path):
    control = build_fixture(tmp_path)
    root = control.directory(control.row(1))
    case = export_case(root / "drb2/trials/2")
    for _ in range(2):
        with download(control, 1) as (stream, size), zipfile.ZipFile(stream) as z:
            assert size > 0
            assert z.read("drb2-2/case-study.json.gz") == case.read_bytes()
            assert json.loads(z.read("manifest.json")) == {
                "benchmark": "drb2",
                "run": "RUN-0001",
                "included": ["2"],
                "missing": ["5"],
            }
    assert not list(root.rglob("*.zip")) and not list(root.rglob("case-studies*.gz"))
    with control.connect() as db:
        db.execute("update runs set status='running' where id=1")
    with pytest.raises(APIError, match="结束"):
        with download(control, 1):
            pass


def test_native_authenticated_zip_download(tmp_path: Path):
    c = build_fixture(tmp_path)
    export_case(c.directory(c.row(1)) / "drb2/trials/2")
    token = c.register("export-test")["token"]
    server = StudioHTTPServer(("127.0.0.1", 0), Handler)
    server.control = c
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def post(fields, origin):
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        try:
            conn.request(
                "POST",
                "/api/runs/1/case-bundle",
                urlencode(fields),
                {"Content-Type": "application/x-www-form-urlencoded", "Origin": origin},
            )
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()

    try:
        origin = f"http://127.0.0.1:{server.server_port}"
        assert post({"token": token}, "https://elsewhere.invalid")[0] == 403
        assert post({"token": "invalid"}, origin)[0] == 401
        status, data = post({"token": token}, origin)
        assert status == 200 and zipfile.is_zipfile(io.BytesIO(data))
    finally:
        server.shutdown()
        server.server_close()
