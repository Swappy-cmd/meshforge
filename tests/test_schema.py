import pytest
from pydantic import ValidationError

from geometry.schema import (EditOperation, EditPlan, Operation, Params,
                             Target, TargetKind, operation_catalog)


def test_catalog_covers_every_operation():
    assert len(operation_catalog()) == len(Operation)


def test_missing_required_parameter_rejected():
    with pytest.raises(ValidationError):
        EditOperation(operation="move_region")


def test_selection_op_rejects_whole_model_target():
    with pytest.raises(ValidationError):
        EditOperation(operation="scale_region",
                      target=Target(kind=TargetKind.WHOLE_MODEL),
                      parameters=Params(scale=1.2))


def test_unknown_operation_rejected():
    with pytest.raises(ValidationError):
        EditOperation(operation="frobnicate_mesh")


def test_unknown_parameter_rejected():
    with pytest.raises(ValidationError):
        Params(dangerous_field=1)


@pytest.mark.parametrize("bad", [0.0, -1, 5000])
def test_insane_scale_rejected(bad):
    with pytest.raises(ValidationError):
        Params(scale=bad)


def test_scale_accepts_per_axis():
    assert Params(scale=[1.2, 1.2, 1.0]).scale == [1.2, 1.2, 1.0]


def test_empty_plan_rejected():
    with pytest.raises(ValidationError):
        EditPlan(prompt="x", operations=[])


def test_plan_roundtrips_through_json():
    p = EditPlan(prompt="x", operations=[
        EditOperation(operation="uniform_scale", parameters=Params(factor=2.0),
                      target=Target(kind=TargetKind.WHOLE_MODEL))])
    assert EditPlan(**p.model_dump(mode="json")).operations[0].parameters.factor == 2.0
