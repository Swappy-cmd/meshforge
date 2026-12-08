"""Deterministic planner tests. These never touch a model, so they are stable
in CI and act as the regression suite for prompt -> operation mapping."""
import numpy as np
import pytest

from geometry.schema import Operation
from geometry.selection import SelectionContext
from models import rule_planner
from models.planner import make_plan, output_schema, _guard_inplane


@pytest.fixture
def sel():
    return SelectionContext(face_indices=[1, 2, 3], label="vent")


CASES = [
    ("Make this vent opening 20% larger",      Operation.SCALE_REGION),
    ("make the vents 15 percent smaller",      Operation.SCALE_REGION),
    ("Increase wall thickness to 2 mm",        Operation.THICKEN_SHELL),
    ("Move this USB-C opening 0.5 mm left",    Operation.MOVE_REGION),
    ("Move this hole 1 mm outward",            Operation.MOVE_REGION),
    ("Remove this boss",                       Operation.DELETE_REGION),
    ("delete this raised section",             Operation.DELETE_REGION),
    ("Create a fillet here",                   Operation.FILLET_REGION),
    ("Add 0.4 mm clearance around this connector", Operation.OFFSET_REGION),
    ("Make these two holes symmetrical",       Operation.MIRROR_REGION),
    ("Make this section flatter",              Operation.SMOOTH_REGION),
    ("scale so the width is 142.5 mm",         Operation.SET_DIMENSION),
    ("repair the mesh",                        Operation.REPAIR_MESH),
    ("shrink this by 0.3mm",                   Operation.OFFSET_REGION),
]


@pytest.mark.parametrize("prompt,expected", CASES)
def test_rule_planner_maps_prompt(prompt, expected, sel):
    plan = rule_planner.plan(prompt, sel)
    assert plan.operations[0].operation is expected
    assert plan.planner == "rules"


def test_percent_larger_and_smaller(sel):
    assert rule_planner.plan("20% larger", sel).operations[0].parameters.scale \
        == pytest.approx(1.2)
    assert rule_planner.plan("20% smaller", sel).operations[0].parameters.scale \
        == pytest.approx(0.8)


@pytest.mark.parametrize("text,mm", [
    ("Increase wall thickness to 2 mm", 2.0),
    ("Increase wall thickness to 0.5 cm", 5.0),
    ("Increase wall thickness to 0.1 inches", 2.54),
])
def test_unit_conversion(text, mm, sel):
    assert rule_planner.plan(text, sel).operations[0].parameters.thickness_mm \
        == pytest.approx(mm)


@pytest.mark.parametrize("text,vec", [
    ("move this 1 mm left",    [-1.0, 0.0, 0.0]),
    ("move this 1 mm right",   [1.0, 0.0, 0.0]),
    ("move this 2 mm up",      [0.0, 0.0, 2.0]),
    ("move this 2 mm down",    [0.0, 0.0, -2.0]),
    ("move this 1 mm forward", [0.0, 1.0, 0.0]),
])
def test_directions(text, vec, sel):
    assert rule_planner.plan(text, sel).operations[0].parameters.offset_mm == vec


def test_remove_is_not_parsed_as_move(sel):
    """'remove' contains 'move' - a substring match here would be a real bug."""
    assert rule_planner.plan("Remove this boss", sel).operations[0].operation \
        is Operation.DELETE_REGION


def test_selection_required_ops_raise_without_selection():
    empty = SelectionContext()
    with pytest.raises(rule_planner.RulePlanError):
        rule_planner.plan("move this 1 mm left", empty)


def test_whole_model_ops_work_without_selection():
    empty = SelectionContext()
    p = rule_planner.plan("Increase wall thickness to 2 mm", empty)
    assert p.operations[0].operation is Operation.THICKEN_SHELL


def test_unmatched_prompt_raises(sel):
    with pytest.raises(rule_planner.RulePlanError):
        rule_planner.plan("please make it beautiful and shiny", sel)


def test_inplane_scale_applied_for_thin_selection(plate, vent_faces):
    sel = SelectionContext(face_indices=vent_faces, label="vent")
    p = rule_planner.plan("make this 20% larger", sel, plate)
    assert p.operations[0].parameters.scale == [1.2, 1.2, 1.0]


def test_guard_corrects_uniform_scale_from_a_model(plate, vent_faces):
    sel = SelectionContext(face_indices=vent_faces, label="vent")
    plan = rule_planner.plan("make this 20% larger", sel)   # no mesh -> scalar
    assert plan.operations[0].parameters.scale == pytest.approx(1.2)
    guarded = _guard_inplane(plan, sel, plate)
    assert guarded.operations[0].parameters.scale == [1.2, 1.2, 1.0]
    assert guarded.warnings, "the correction must be visible, not silent"


def test_make_plan_falls_back_to_rules_without_provider(sel):
    p = make_plan("make this 20% larger", sel, None, provider=None)
    assert p.planner == "rules"


def test_duplicate_operations_are_collapsed():
    """A repeated op would square the effect: 1.2 twice is 1.44, not 1.2."""
    from models.planner import _to_edit_plan
    raw = {"interpretation": "x", "operations": [
        {"operation": "scale_region", "scale": 1.2},
        {"operation": "scale_region", "scale": 1.2}]}
    sel = SelectionContext(face_indices=[1, 2], label="vent")
    plan = _to_edit_plan(raw, "p", sel, "test")
    assert len(plan.operations) == 1
    assert plan.warnings and "duplicate" in plan.warnings[0].lower()


def test_distinct_operations_of_same_type_are_kept():
    """'move left then up' is two legitimate move_region ops."""
    from models.planner import _to_edit_plan
    raw = {"interpretation": "x", "operations": [
        {"operation": "move_region", "offset_mm": [-1, 0, 0]},
        {"operation": "move_region", "offset_mm": [0, 0, 1]}]}
    sel = SelectionContext(face_indices=[1, 2])
    plan = _to_edit_plan(raw, "p", sel, "test")
    assert len(plan.operations) == 2
    assert not plan.warnings


def test_irrelevant_parameters_are_dropped():
    """A model may volunteer parameters an operation does not read; they must
    not appear in the plan the user approves."""
    from models.planner import _to_edit_plan
    raw = {"interpretation": "x", "operations": [
        {"operation": "scale_region", "scale": 1.2,
         "axis": "z", "target_mm": 3.56, "thickness_mm": 9.9}]}
    sel = SelectionContext(face_indices=[1, 2], label="vent")
    plan = _to_edit_plan(raw, "p", sel, "test")
    p = plan.operations[0].parameters
    assert p.scale == pytest.approx(1.2)
    assert p.axis is None and p.target_mm is None and p.thickness_mm is None


def test_relevant_covers_every_operation():
    from geometry.schema import RELEVANT, REQUIRED
    assert set(RELEVANT) == set(Operation)
    for op in Operation:
        assert set(REQUIRED[op]) <= RELEVANT[op], op


def test_output_schema_shape():
    s = output_schema()
    ops = s["properties"]["operations"]["items"]["properties"]
    assert set(Operation) == {Operation(v) for v in ops["operation"]["enum"]}
    assert ops["scale_xyz"]["minItems"] == 3


@pytest.mark.parametrize("prompt,axis,deg", [
    ("stand it upright",              "x", 90.0),
    ("rotate 90 degrees about x",     "x", 90.0),
    ("rotate it 45 degrees about z",  "z", 45.0),
    ("lay it flat",                   "x", 90.0),
])
def test_rotation_prompts(prompt, axis, deg):
    p = rule_planner.plan(prompt, SelectionContext())
    op = p.operations[0]
    assert op.operation is Operation.ROTATE_MODEL
    assert op.parameters.axis == axis
    assert op.parameters.degrees == pytest.approx(deg)


def test_rotate_is_a_whole_model_operation():
    """It must not demand a selection."""
    p = rule_planner.plan("stand it upright", SelectionContext())
    assert p.operations[0].target.kind.value == "whole_model"


# --- repair round-trip ----------------------------------------------------
# From the first real scan: qwen3.5:4b answered "scale this 10%" with
# target_mm/plane and a note reading "Scale x and y by 1.10, keep z at 1.0" -
# correct reasoning, wrong fields. Echoing a pydantic traceback did not recover
# it; handing back the exact template for the operation it already chose does.

def test_repair_hint_names_the_right_fields():
    from models.planner import _repair_hint
    raw = {"operations": [{"operation": "scale_region",
                           "target_mm": 47.45, "plane": "xy",
                           "note": "Scale x and y by 1.10, keep z at 1.0"}]}
    hint = _repair_hint(raw, ValueError("requires parameter(s): scale"))
    assert "scale_region" in hint
    assert "scale_xyz" in hint          # concrete template for the retry
    assert "not in a note" in hint


def test_repair_hint_handles_unknown_operation():
    from models.planner import _repair_hint
    hint = _repair_hint({"operations": [{"operation": "nonsense"}]},
                        ValueError("bad"))
    assert "Return corrected JSON" in hint


def test_repair_hint_survives_empty_output():
    from models.planner import _repair_hint
    assert _repair_hint(None, ValueError("x"))
    assert _repair_hint({}, ValueError("x"))


def test_system_prompt_lists_parameters_per_operation():
    from models.planner import system_prompt
    sp = system_prompt()
    assert "parameters:" in sp
    assert "`scale`" in sp
    assert "scale_xyz" in sp


# --- found by the first generative pipeline run ----------------------------
# "scale so the length is 134.5 mm" mapped 'length' to x, but the generated
# mesh's longest axis was y -> 134.5 x 215.7 x 75.5 mm. Generated and scanned
# meshes arrive in arbitrary orientations, so 'length' must mean the longest
# dimension, resolved at runtime.

def test_length_means_longest_axis_not_x():
    p = rule_planner.plan("scale so the length is 134.5 mm", SelectionContext())
    assert p.operations[0].parameters.axis == "longest"


def test_longest_axis_resolves_at_runtime(plate):
    """plate is 120 x 80 x 3: longest is x. Rotate it so longest is y and the
    same op must still calibrate the right axis."""
    from geometry.ops import REGISTRY
    from geometry.schema import Operation, Params
    import trimesh
    m = plate.copy()
    m.apply_transform(trimesh.transformations.rotation_matrix(
        np.radians(90), [0, 0, 1]))
    assert int(np.argmax(m.extents)) == 1
    r = REGISTRY[Operation.SET_DIMENSION](m, None,
                                          Params(axis="longest", target_mm=134.5))
    assert r.mesh.extents[1] == pytest.approx(134.5, rel=1e-9)
    assert r.metrics["axis"] == "y" and r.metrics["axis_requested"] == "longest"


def test_shortest_axis_resolves(plate):
    from geometry.ops import REGISTRY
    from geometry.schema import Operation, Params
    r = REGISTRY[Operation.SET_DIMENSION](plate, None,
                                          Params(axis="shortest", target_mm=4.6))
    assert r.mesh.extents[2] == pytest.approx(4.6, rel=1e-9)


@pytest.mark.parametrize("text,mm", [
    ("make this 0.5 mm thicker", 0.5),
    ("make this 0.3mm thinner", -0.3),
    ("0.4 mm fatter", 0.4),
])
def test_n_mm_thicker_offsets_selection(text, mm, sel):
    """Number BEFORE the word did not parse; the edit silently did not run."""
    op = rule_planner.plan(text, sel).operations[0]
    assert op.operation is Operation.OFFSET_REGION
    assert op.parameters.distance_mm == pytest.approx(mm)


@pytest.mark.parametrize("text", ["remove floating fragments", "delete the debris",
                                  "get rid of stray pieces", "remove crumbs"])
def test_fragment_words_win_over_delete_region(text):
    """'remove fragments' must not be parsed as delete_region (which needs a
    selection and would remove the user's selected faces instead)."""
    p = rule_planner.plan(text, SelectionContext())
    assert p.operations[0].operation is Operation.REMOVE_FRAGMENTS


def test_rule_planner_depth_only_calibration():
    from geometry.schema import Operation
    p = rule_planner.plan("set the shortest axis to 46 mm only, without changing the other axes", None)
    op = p.operations[0]
    assert op.operation == Operation.SET_DIMENSION and op.parameters.axis == "shortest"
    assert op.parameters.target_mm == 46.0 and op.parameters.uniform is False
    p2 = rule_planner.plan("make the depth 46 mm", None)
    assert p2.operations[0].parameters.uniform is True
