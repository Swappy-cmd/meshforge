import pytest

from app.project import Project, ProjectError


def test_create_makes_layout(tmp_path):
    p = Project.create(tmp_path / "x", "x")
    for d in ("source", "photos", "mesh", "revisions", "measurements",
              "selections", "exports"):
        assert (p.root / d).is_dir()
    assert (p.root / "metadata.json").exists()
    assert p.head is None and not p.can_undo and not p.can_redo


def test_create_twice_fails(tmp_path):
    Project.create(tmp_path / "x", "x")
    with pytest.raises(ProjectError):
        Project.create(tmp_path / "x", "x")


def test_import_creates_first_revision(project, plate_stl):
    rev = project.import_mesh(plate_stl)
    assert rev.id == "v001" and rev.parent is None
    assert project.head == "v001"
    assert (project.root / "revisions" / "v001.npz").exists()
    assert (project.root / "mesh" / "plate.stl").exists()


def test_revision_storage_is_exact(loaded):
    """Revision storage must not lose precision: selections and dimensions
    depend on vertices coming back bit-for-bit."""
    import numpy as np
    m = loaded.load_head()
    m = m.copy()
    m.vertices += 0.000123456789
    rev = loaded.commit(m, label="precision")
    back = loaded.load_revision(rev.id)
    assert np.array_equal(back.vertices, m.vertices)
    assert np.array_equal(back.faces, m.faces)


def test_import_preserves_geometry(loaded, plate):
    """STL round-trip reorders vertices; the geometry must still match."""
    import numpy as np
    back = loaded.load_head()
    assert len(back.faces) == len(plate.faces)
    assert back.volume == pytest.approx(plate.volume, rel=1e-9)
    assert np.allclose(np.sort(back.extents), np.sort(plate.extents))
    assert back.is_watertight


def test_import_merges_stl_vertices(loaded):
    """STL duplicates vertices; without merging nothing is ever watertight."""
    m = loaded.load_head()
    assert m.is_watertight
    assert len(m.vertices) < len(m.faces) * 3


def test_undo_redo(loaded):
    m = loaded.load_head()
    loaded.commit(m, label="a")
    loaded.commit(m, label="b")
    assert loaded.head == "v003"
    assert loaded.undo() == "v002"
    assert loaded.undo() == "v001"
    assert not loaded.can_undo
    assert loaded.redo() == "v002"
    assert loaded.redo() == "v003"
    assert not loaded.can_redo


def test_new_commit_clears_redo(loaded):
    m = loaded.load_head()
    loaded.commit(m, label="a")
    loaded.undo()
    assert loaded.can_redo
    loaded.commit(m, label="b")
    assert not loaded.can_redo


def test_restore_is_append_only(loaded):
    m = loaded.load_head()
    loaded.commit(m, label="a")
    n = len(loaded.revisions)
    rev = loaded.restore("v001")
    assert len(loaded.revisions) == n + 1
    assert rev.metrics["restored_from"] == "v001"
    assert loaded.head == rev.id


def test_reopen_persists(loaded):
    head = loaded.head
    again = Project.open(loaded.root)
    assert again.head == head
    assert len(again.revisions) == len(loaded.revisions)


def test_measurement_recorded(project):
    project.add_measurement("width", 142.5)
    assert project.summary()["measurements"][0]["value_mm"] == 142.5
