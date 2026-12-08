import sys
from pathlib import Path

import pytest
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.make_sample import vented_plate  # noqa: E402


@pytest.fixture
def plate() -> trimesh.Trimesh:
    return vented_plate()


@pytest.fixture
def plate_stl(tmp_path, plate) -> Path:
    p = tmp_path / "plate.stl"
    plate.export(str(p))
    return p


@pytest.fixture
def project(tmp_path):
    from app.project import Project
    return Project.create(tmp_path / "proj", "testproj")


@pytest.fixture
def loaded(project, plate_stl):
    project.import_mesh(plate_stl)
    return project


@pytest.fixture
def vent_faces(plate):
    import numpy as np
    c = plate.triangles_center
    return np.where((c[:, 0] > -38.5) & (c[:, 0] < -31.5)
                    & (c[:, 1] > -7.5) & (c[:, 1] < 27.5))[0].tolist()


@pytest.fixture
def uv_seam_mesh(tmp_path):
    """A watertight cube exported the way scanning apps export: per-face UVs."""
    from scripts.make_sample import uv_seam_obj
    return uv_seam_obj(tmp_path / "seam.obj")
