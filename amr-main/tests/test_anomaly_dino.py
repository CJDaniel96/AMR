from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch
from xml.etree import ElementTree as ET

import pytest
import torch
from PIL import Image

from libs.panel import inspect_panel
from main import AMR
from modules.JQ_C13SiPSMT2Inspection.JQ_C13SiPSMT2Inspection import DinoInspector, JQ_C13SiPSMT2Inspection, centered_box


def detection(rows):
    data = torch.tensor(rows).reshape(-1, 5)
    boxes = MagicMock()
    boxes.cpu.return_value = SimpleNamespace(xyxy=data[:, :4], conf=data[:, 4])
    boxes.__len__.return_value = len(rows)
    return SimpleNamespace(orig_shape=(100, 200), boxes=boxes)


@pytest.mark.parametrize(("rows", "expected"), [
    ([], ("NG", "Missing")),
    ([[111, 40, 131, 60, .99]], ("NG", "OffCenter")),
    ([[90, 51, 110, 71, .99]], ("NG", "OffCenter")),
])
def test_skip_dino_outside_center(rows, expected, tmp_path):
    model = inspector(rows)
    assert model.predict(sample(tmp_path)) == expected
    model.inspectors["J390X"].classify.assert_not_called()


def inspector(rows):
    with patch(f"{JQ_C13SiPSMT2Inspection.__module__}.DinoInspector", side_effect=lambda *args: Mock()):
        model = JQ_C13SiPSMT2Inspection()
    model.yolo = Mock()
    model.yolo.names = dict(enumerate(["NW", "J390X", "J5001", "J5000", "NE", "J3900"]))
    model.yolo.predict.return_value = [detection(rows)]
    return model


def sample(tmp_path):
    path = tmp_path / "元件.png"
    image = Image.new("RGB", (200, 100))
    image.paste("red", (90, 45, 110, 55))
    image.save(path)
    return {"top": path, "comp_name": "J3901"}


def test_boundary_clipping_and_rounding():
    result = detection([[110, 50, 130, 70, .8]])
    assert centered_box(result, (.1, .1)) == (110, 50, 130, 70)
    result = detection([[-5, 0.1, 202, 99.9, .8]])
    assert centered_box(result, (.001, .001)) == (0, 0, 200, 100)


@pytest.mark.parametrize(("flag", "expected"), [(True, ("NG", "Anomaly")), (False, ("OK", "OK"))])
def test_nearest_then_confidence_and_rgb_crop(tmp_path, flag, expected):
    model = inspector([[95, 40, 125, 60, .99], [80, 40, 120, 60, .5], [90, 45, 110, 55, .7]])
    model.inspectors["J390X"].classify.return_value = (flag, .2)
    assert model.predict(sample(tmp_path)) == expected
    assert model.yolo.predict.call_args.kwargs["classes"] == [1]
    crop, = model.inspectors["J390X"].classify.call_args.args
    assert crop.size == (20, 10)
    assert crop.getcolors() == [(200, (255, 0, 0))]


def test_calibration_and_checkpoint_decisions():
    dino = DinoInspector.__new__(DinoInspector)
    dino.device, dino.size, dino.threshold = "cpu", 28, .25
    output = SimpleNamespace(pred_score=torch.tensor(.25), pred_label=torch.tensor(True))
    dino.model = Mock(return_value=output)
    image = Image.new("RGB", (20, 10), "red")
    assert dino.classify(image) == (False, .25)
    tensor, = dino.model.call_args.args
    assert tensor.shape == (1, 3, 28, 28)
    assert tensor[0, 0, 0, 0].item() == pytest.approx((124 / 255 - .485) / .229, abs=1e-7)
    output.pred_score = torch.tensor(.5)
    assert dino.classify(image) == (True, .5)
    dino.threshold = None
    output.pred_score = torch.tensor(.1)
    assert dino.classify(image)[0] is True
    assert dino.model.call_args.args[0].shape == (1, 3, 10, 20)
    output.pred_label = None
    with pytest.raises(ValueError, match="pred_label"):
        dino.classify(image)
    output.pred_score = torch.tensor(float("nan"))
    with pytest.raises(ValueError, match="Non-finite"):
        dino.classify(image)


@pytest.mark.parametrize(("name", "key"), [
    ("J3901", "J390X"), ("J3902", "J390X"), ("J390X", "J390X"), ("J3900", "J3900"),
    ("J5000_RF", "J5000"), ("J5001_RF", "J5001"), ("NE_GND_SPRING", "NE"),
    ("NW_GND_SPRING", "NW"), ("NW", "NW"), ("NE", "NE"), ("U3300", "U3300"),
])
def test_xml_component_routing(name, key, tmp_path):
    model = inspector([[90, 45, 110, 55, .9]])
    model.inspectors[key].classify.return_value = (False, .1)
    worker = AMR.__new__(AMR)
    worker.modules = {type(model).__name__: model}
    sample(tmp_path)
    tree = ET.ElementTree(ET.fromstring(f"""<Panel><Board imulti="4">
        <Component CompName="{name}_4" PartNo="CON-F19RTSM-4MT-P3-FH80AP" MachineDefect="Shift">
            <CompImage><Image PicPath1="元件.png" PicPath2=""/></CompImage>
            <Window PicPath1="元件.png"/>
        </Component></Board></Panel>"""))
    inspect_panel(tree, tmp_path, worker._inference)
    component = tree.find(".//Component")
    assert component.get("Group_type") == "C13SiPSMT2Inspection"
    assert component.get("AI_result") == component.find("Window").get("AI_result") == "OK"
    assert component.get("is_covered") == "True"
    for other, dino in model.inspectors.items():
        assert dino.classify.call_count == int(other == key)
    image, = model.inspectors[key].classify.call_args.args
    if key == "U3300":
        model.yolo.predict.assert_not_called()
        assert image.size == (200, 100)
    else:
        index, = model.yolo.predict.call_args.kwargs["classes"]
        assert model.yolo.names[index] == key
        assert image.size == (20, 10)


def test_unknown_component_does_not_claim_other_modules_work():
    model = inspector([])
    assert not model.matches({"comp_name": "J39010"})
    assert not model.matches({"comp_name": "UNRELATED"})


def test_missing_class_is_configuration_error(tmp_path):
    model = inspector([])
    model.yolo.names = {0: "J3900"}
    with pytest.raises(ValueError, match="J390X"):
        model.predict(sample(tmp_path))
    model.yolo.predict.assert_not_called()
