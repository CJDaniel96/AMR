from xml.etree import ElementTree as ET

from ARS2AMR.ARS2AMR import ARS_func


def test_existing_error_is_preserved(tmp_path):
    folder = tmp_path / "errors"
    folder.mkdir()
    existing = folder / "bad.xml"
    existing.write_bytes(b"old")
    source = tmp_path / existing.name
    source.write_bytes(b"new")
    ARS_func().move_error(source, folder, ValueError())
    assert existing.read_bytes() == b"old"
    assert sorted(f.read_bytes() for f in folder.glob("*.xml")) == [b"new", b"old"]


def test_none_placeholder_is_not_a_file(tmp_path):
    tree = ET.ElementTree(ET.fromstring('<Panel Status="FAIL"><Image PicPath1="None" PicPath2="side.jpg"/></Panel>'))
    (tmp_path / "None").write_bytes(b"placeholder")
    (tmp_path / "side.jpg").write_bytes(b"image")
    copies = ARS_func().prepare_images(tree, tmp_path / "panel.xml", "123", "prefix@")
    assert copies == {"prefix@side.jpg": tmp_path / "side.jpg"}
    assert tree.find("Image").get("PicPath1") == ""
