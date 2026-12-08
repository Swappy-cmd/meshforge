"""Full-pipeline integration tests.

These run the real HTTP API against a temporary workspace, with the planner
forced to `rules` so the suite is deterministic and needs no model running.
"""
import numpy as np
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("MESHFORGE_WORKSPACE", str(tmp_path / "ws"))
    import backend.core.config as cfg
    import importlib
    importlib.reload(cfg)
    import backend.main as main
    importlib.reload(main)
    return TestClient(main.app)


@pytest.fixture
def proj(client, plate_stl):
    client.post("/api/projects", json={"name": "it"})
    with plate_stl.open("rb") as fh:
        r = client.post("/api/projects/it/import",
                        files={"file": ("plate.stl", fh, "application/octet-stream")})
    assert r.status_code == 200, r.text
    return "it"


def vent_of(client, proj):
    m = client.get(f"/api/projects/{proj}/mesh").json()
    pos = np.array(m["positions"]).reshape(-1, 3, 3)
    c = pos.mean(axis=1)
    return np.where((c[:, 0] > -38.5) & (c[:, 0] < -31.5)
                    & (c[:, 1] > -7.5) & (c[:, 1] < 27.5))[0].tolist()


def test_health_and_diagnostics(client):
    assert client.get("/api/health").json()["ok"]
    d = client.get("/api/diagnostics").json()
    assert "gpu" in d and "geometry_packages" in d
    assert client.get("/api/diagnostics/text").status_code == 200


def test_operation_catalog_served(client):
    assert len(client.get("/api/operations").json()["operations"]) == 14


def test_import_then_mesh(client, proj):
    m = client.get(f"/api/projects/{proj}/mesh").json()
    assert m["face_count"] == 148
    assert m["is_watertight"] is True
    assert m["extents"] == [120.0, 80.0, 3.0]
    assert len(m["positions"]) == m["face_count"] * 9


def test_unsupported_import_rejected(client, proj, tmp_path):
    bad = tmp_path / "x.txt"
    bad.write_text("not a mesh")
    with bad.open("rb") as fh:
        r = client.post(f"/api/projects/{proj}/import",
                        files={"file": ("x.txt", fh, "text/plain")})
    assert r.status_code == 400


def test_full_edit_cycle(client, proj):
    """plan -> preview -> apply -> undo -> redo -> validate -> export."""
    faces = vent_of(client, proj)
    assert len(faces) == 8

    # 1. plan with preview; nothing is committed yet
    r = client.post(f"/api/projects/{proj}/plan", json={
        "prompt": "Make this vent opening 20% larger",
        "face_indices": faces, "label": "vent", "prefer": "rules"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["plan"]["operations"][0]["operation"] == "scale_region"
    assert d["plan"]["operations"][0]["parameters"]["scale"] == [1.2, 1.2, 1.0]
    assert d["preview"]["face_count"] == 148
    assert d["steps"][0]["metrics"]["area_change_pct"] == pytest.approx(20.0, abs=0.5)
    assert any("Planned operation" in l for l in d["explain"])
    assert client.get(f"/api/projects/{proj}").json()["head"] == "v001"

    # 2. apply
    r = client.post(f"/api/projects/{proj}/apply", json={
        "plan": d["plan"], "face_indices": faces, "label": "vent"})
    assert r.status_code == 200, r.text
    applied = r.json()
    assert applied["revision"] == "v002"
    assert applied["validation"]["printable"] is True

    # 3. a second, different edit
    r = client.post(f"/api/projects/{proj}/plan", json={
        "prompt": "Move this 0.5 mm left", "face_indices": faces,
        "prefer": "rules"})
    plan2 = r.json()["plan"]
    r = client.post(f"/api/projects/{proj}/apply", json={
        "plan": plan2, "face_indices": faces})
    assert r.json()["revision"] == "v003"

    # 4. undo / redo
    assert client.post(f"/api/projects/{proj}/undo").json()["head"] == "v002"
    assert client.post(f"/api/projects/{proj}/undo").json()["head"] == "v001"
    assert client.post(f"/api/projects/{proj}/redo").json()["head"] == "v002"

    # 5. validate the current head
    v = client.get(f"/api/projects/{proj}/validate").json()
    assert v["printable"] is True

    # 6. export STL and 3MF
    for fmt in ("stl", "3mf"):
        r = client.post(f"/api/projects/{proj}/export", json={"format": fmt})
        assert r.status_code == 200, r.text
        e = r.json()
        assert e["bytes"] > 0 and e["file"].endswith(fmt)
        assert client.get(e["download"]).status_code == 200

    # 7. history survived
    s = client.get(f"/api/projects/{proj}").json()
    assert [x["id"] for x in s["revisions"]] == ["v001", "v002", "v003"]
    assert s["head"] == "v002"


def test_calibration_rescales(client, proj):
    """Two points 120 mm apart in model space, declared to be 142.5 mm."""
    r = client.post(f"/api/projects/{proj}/calibrate", json={
        "point_a": [-60, 0, 0], "point_b": [60, 0, 0],
        "real_distance": 142.5, "unit": "mm"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["factor"] == pytest.approx(142.5 / 120.0)
    assert d["mesh"]["extents"][0] == pytest.approx(142.5, rel=1e-6)
    assert client.get(f"/api/projects/{proj}").json()["calibrated"] is True


def test_calibration_in_inches(client, proj):
    r = client.post(f"/api/projects/{proj}/calibrate", json={
        "point_a": [-60, 0, 0], "point_b": [60, 0, 0],
        "real_distance": 5.0, "unit": "in"})
    assert r.json()["mesh"]["extents"][0] == pytest.approx(127.0, rel=1e-6)


def test_calibration_rejects_coincident_points(client, proj):
    r = client.post(f"/api/projects/{proj}/calibrate", json={
        "point_a": [0, 0, 0], "point_b": [0, 0, 0], "real_distance": 10})
    assert r.status_code == 400


def test_stale_selection_is_rejected(client, proj):
    """A selection made on a different mesh must not be applied silently."""
    r = client.post(f"/api/projects/{proj}/plan", json={
        "prompt": "Make this 20% larger", "face_indices": [999999],
        "prefer": "rules"})
    assert r.status_code == 400
    assert "outside this mesh" in r.text


def test_undo_at_root_is_refused(client, proj):
    """v001 has no parent, so there is nothing to undo."""
    r = client.post(f"/api/projects/{proj}/undo")
    assert r.status_code == 409
    assert client.get(f"/api/projects/{proj}").json()["head"] == "v001"


def test_restore_appends(client, proj):
    faces = vent_of(client, proj)
    p = client.post(f"/api/projects/{proj}/plan", json={
        "prompt": "Make this 20% larger", "face_indices": faces,
        "prefer": "rules"}).json()["plan"]
    client.post(f"/api/projects/{proj}/apply",
                json={"plan": p, "face_indices": faces})
    r = client.post(f"/api/projects/{proj}/restore/v001")
    assert r.status_code == 200
    s = r.json()["summary"]
    assert len(s["revisions"]) == 3 and s["head"] == "v003"


def test_project_files_on_disk(client, proj, tmp_path):
    from pathlib import Path
    root = Path(client.get("/api/projects").json()["workspace"]) / proj
    assert (root / "metadata.json").exists()
    assert (root / "mesh" / "plate.stl").exists()
    assert (root / "revisions" / "v001.npz").exists()
    assert (root / "revisions" / "v001.json").exists()


def test_export_blocked_then_forced(client, proj, tmp_path, plate):
    """A deliberately broken mesh must be refused, then exportable on demand."""
    import trimesh
    broken = trimesh.Trimesh(vertices=plate.vertices, faces=plate.faces[:-8],
                             process=False)
    p = tmp_path / "broken.ply"
    broken.export(str(p))
    client.post("/api/projects", json={"name": "bad"})
    with p.open("rb") as fh:
        client.post("/api/projects/bad/import",
                    files={"file": ("broken.ply", fh, "application/octet-stream")})
    r = client.post("/api/projects/bad/export", json={"format": "stl"})
    assert r.status_code == 422 and "validation errors" in r.text
    r = client.post("/api/projects/bad/export",
                    json={"format": "stl", "repair": True, "allow_errors": True})
    assert r.status_code == 200
