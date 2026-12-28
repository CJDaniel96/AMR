"""Keep every prediction attached to its source component and image."""

from pathlib import PureWindowsPath


def identifier(value):
    if not value.strip() or value in {".", ".."} or any(c in value for c in '/\\:<>|"?*'):
        raise ValueError(f"Invalid output identifier: {value!r}")
    return value


def image_path(root, raw):
    if not raw.strip() or raw.strip().lower() == "none":
        return ""
    relative = PureWindowsPath(raw)
    if relative.anchor or ".." in relative.parts or not relative.name:
        raise ValueError(f"Expected a relative image path: {raw}")
    return str(root.joinpath(*relative.parts))


def inspect_panel(tree, root, infer):
    markers = []
    for component in tree.iter("Component"):
        name, _, number = identifier(component.attrib["CompName"]).rpartition("_")
        if not name:
            name, number = component.attrib["CompName"], ""
        base = dict(comp_name=name, comp_name_no=number, part_no=component.attrib["PartNo"],
                    machine_defect=component.attrib["MachineDefect"],
                    product_name=tree.getroot().get("cModel"), ai_result="NG",
                    ai_defect="AI_NC", is_covered="False")
        predictions = []
        for image in component.iter("Image"):
            params = base | {
                "top": image_path(root, image.get("PicPath1", "")),
                "side": image_path(root, image.get("PicPath2", "")),
            }
            infer(params)
            predictions.append(params)

        # Each component has one result. Keep the first failure in XML order.
        result = next((p for p in predictions if p["ai_result"] == "NG"),
                      predictions[0] if predictions else base)
        component.attrib.update(AI_result=result["ai_result"], AI_Defect=result["ai_defect"],
                                is_covered=result["is_covered"], Group_type=result["part_no"])
        for window in component.findall("Window"):
            top = image_path(root, window.get("PicPath1", ""))
            side = image_path(root, window.get("PicPath2", ""))
            matches = [p["ai_result"] for p in predictions
                       if (top and top == p["top"]) or (side and side == p["side"])]
            if matches:
                window.set("AI_result", "NG" if "NG" in matches else "OK")
        markers.append(f'{name}@{number}_side_{result["ai_result"]}.txt')
    return markers
