import json
from pathlib import Path
from queue import Queue
from threading import RLock
from xml.etree import ElementTree as ET

import pytest
from watchdog.events import FileCreatedEvent, FileModifiedEvent, FileMovedEvent

import module_watchdog
from ARS2AMR.ARS2AMR import ARS_func
from libs.panel import inspect_panel
from main import AMR, FileHandler


@pytest.fixture
def worker(tmp_path):
    folders = {key: tmp_path / key for key in (
        "input_xml_folder", "output_xml_folder", "panel_folder", "ai_result_folder", "sfctemp_folder"
    )}
    folders["input_xml_folder"].mkdir()
    return AMR({"folder_path": folders, "site_info": {"modules": {}}, "settings": {"debug_mode": False}})


def test_transfer_to_inference(worker, tmp_path):
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"folder_path": {
        "src_xml": "source", "folder_sfcTemp": "sfctemp_folder", "folder_AMR": "input_xml_folder",
        "folder_AMR_Error_Image": "image_error", "folder_AMR_Error_Xml": "xml_error",
    }}))
    source = tmp_path / "SN_1-X_20260101010101.xml"
    source.write_text("""<Panel Status="FAIL"><Board>
        <Component CompName="C_1_2" PartNo="C" MachineDefect="Shift">
            <CompImage><Image PicPath2="side.jpg"/></CompImage>
            <Window PicPath2="side.jpg"/>
        </Component></Board></Panel>""")
    (tmp_path / "side.jpg").write_bytes(b"side")
    ARS_func(config).process_file(source)
    path = worker.input_xml_folder / "20260101010101_SN_1-X_T.xml"
    queue = Queue()
    handler = FileHandler(queue)
    handler.on_created(FileCreatedEvent(str(path) + ".tmp"))
    handler.on_moved(FileMovedEvent("temporary.tmp", str(path)))
    assert queue.get_nowait() == path and queue.empty()

    class Model:
        required_views = ("side",)
        configs = {"pkg_type": {"C": []}, "ai_defect": ["Shift"]}

        def predict(self, params):
            assert Path(params["side"]).read_bytes() == b"side"
            return "OK", "OK"

    worker.modules["Test_C"] = Model()
    worker._progress(path)
    assert not path.exists()
    assert (worker.panel_folder / "SN_1-X.txt").exists()
    assert (worker.ai_result_folder / "SN_1-X/C_1@2_side_OK.txt").exists()
    tree = ET.parse(worker.output_xml_folder / path.name)
    assert tree.find(".//Window").get("AI_result") == "OK"


def test_component_alignment_and_exact_window_match(tmp_path):
    tree = ET.ElementTree(ET.fromstring("""<Panel>
        <Component CompName="A_1" PartNo="X" MachineDefect="Shift">
            <Image PicPath1="xa.jpg"/><Image PicPath1="b.jpg"/>
            <Window PicPath1="a.jpg" PicPath2=""/><Window PicPath1="xa.jpg"/>
            <Window PicPath1="b.jpg"/>
        </Component>
        <Component CompName="B_2" PartNo="Y" MachineDefect="Shift"/>
        <Component CompName="C_3" PartNo="Z" MachineDefect="Shift"><Image PicPath1="c.jpg"/></Component>
    </Panel>"""))

    def infer(params):
        label = "NG" if Path(params["top"]).name == "b.jpg" else "OK"
        params.update(ai_result=label, ai_defect=label)

    markers = inspect_panel(tree, tmp_path, infer)
    assert markers == ["A@1_side_NG.txt", "B@2_side_NG.txt", "C@3_side_OK.txt"]
    assert [c.get("AI_Defect") for c in tree.iter("Component")] == ["NG", "AI_NC", "OK"]
    assert [w.get("AI_result") for w in tree.iter("Window")] == [None, "OK", "NG"]


def test_bad_file_does_not_stop_following_file(worker):
    bad = worker.input_xml_folder / "20260101010101_BAD_T.xml"
    bad.write_text("<Panel><Component/></Panel>")
    worker._process_one(bad)
    assert bad.exists() and not worker.panel_folder.exists()
    good = worker.input_xml_folder / "20260101010101_GOOD_T.xml"
    good.write_text("<Panel/>")
    worker._process_one(good)
    assert (worker.panel_folder / "GOOD.txt").exists()


def test_reload_on_first_event_and_keep_working_model_on_failure(monkeypatch):
    models = {"A": "old"}
    handler = module_watchdog.FileHandler(models, "A", "A.py", RLock())
    monkeypatch.setattr(module_watchdog, "load_module", lambda name, path: "new")
    handler.dispatch(FileModifiedEvent("configs.json"))
    assert models["A"] == "new"

    def fail(*args):
        raise ValueError()

    monkeypatch.setattr(module_watchdog, "load_module", fail)
    handler.dispatch(FileMovedEvent("temp", "A.py"))
    assert models["A"] == "new"


def test_mail_only_sends_when_called(monkeypatch):
    from unittest.mock import Mock

    post = Mock()
    monkeypatch.setattr("requests.post", post)
    monkeypatch.setenv("AMR_MAIL_TOKEN", "example")
    monkeypatch.setenv("AMR_MAIL_URL", "https://example.invalid")
    from mail import EmailSender

    sender = EmailSender()
    post.assert_not_called()
    sender.send_email(["test@example.invalid"], "Test", sender.build_table_html([["A&B"]]))
    post.assert_called_once()
    assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer example"
    assert "A&amp;B" in post.call_args.kwargs["data"]["messageContent"]


def test_missing_required_view_is_uncovered(worker):
    class Model:
        required_views = ("top", "side")
        configs = {"pkg_type": {"C": []}, "ai_defect": ["Shift"]}

        def predict(self, params):
            pytest.fail("Missing view passed to inference")

    worker.modules["Test_C"] = Model()
    tree = ET.ElementTree(ET.fromstring("""<Panel>
        <Component CompName="C_1" PartNo="C" MachineDefect="Shift">
            <Image PicPath2="side.jpg"/>
        </Component></Panel>"""))
    inspect_panel(tree, worker.sfctemp_folder, worker._inference)
    component = tree.find("Component")
    assert component.get("AI_result") == "NG"
    assert component.get("AI_Defect") == "AI_NC"
    assert component.get("is_covered") == "False"


def test_sample_reaches_normalizer(worker):
    from shutil import copyfile

    from aoi_normalizer.config import load_config
    from aoi_normalizer.holly_parser import parse_holly_xml

    base = Path(__file__).resolve().parents[1]
    sample = next((base / "data/amr/sample_data").glob("*.xml"))
    path = worker.input_xml_folder / sample.name
    copyfile(sample, path)
    worker._progress(path)
    config = load_config(base.parent / "NormalizationForDB/config/local.example.json")
    content = (worker.output_xml_folder / sample.name).read_bytes()
    panel, = parse_holly_xml(content, config)
    assert panel.ok_records and panel.ng_records
    assert all(row["AI_Result"] == "0" for row in panel.ng_records)
