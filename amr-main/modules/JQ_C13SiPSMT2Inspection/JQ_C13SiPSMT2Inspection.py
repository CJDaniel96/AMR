"""Route each AOI component to its own AnomalyDINO model."""

import json
import math
from functools import cached_property
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision.transforms import functional as F

from libs.utils import Logger


def centered_box(result, tolerance):
    """Rank by normalized center distance, breaking ties by confidence."""
    height, width = result.orig_shape
    tx, ty = tolerance
    candidates = []
    if result.boxes is None:
        raise ValueError("Expected a YOLO detection model with bounding boxes")
    boxes = result.boxes.cpu()
    for coords, conf in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), strict=True):
        x1, y1, x2, y2 = coords
        if not all(map(math.isfinite, (*coords, conf))):
            raise ValueError("Non-finite YOLO detection")
        x1, x2 = max(0, x1), min(width, x2)
        y1, y2 = max(0, y1), min(height, y2)
        if x1 >= x2 or y1 >= y2:
            continue
        dx = abs(x1 + x2 - width) / (2 * width)
        dy = abs(y1 + y2 - height) / (2 * height)
        if dx <= tx and dy <= ty:
            box = (math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2))
            candidates.append((dx * dx + dy * dy, -conf, box))
    return min(candidates)[2] if candidates else None


class DinoInspector:
    def __init__(self, path, device, component):
        self.device = device
        self.threshold = None
        if path.is_dir():
            # AOI training output from anomaly-detection/examples/aoi_dino.py.
            from anomalib.models.image.anomaly_dino.torch_model import AnomalyDINOModel

            meta = json.loads((path / "config.json").read_text(encoding="utf-8-sig"))
            if meta.get("component", component) != component:
                raise ValueError(f"Expected {component} memory bank in {path}")
            self.size = meta["size"]
            self.threshold = float(meta["threshold"])
            if not math.isfinite(self.threshold) or self.size <= 0:
                raise ValueError(f"Invalid AnomalyDINO calibration in {path}")
            bank = torch.load(path / "bank.pt", map_location="cpu", weights_only=True)
            if bank.ndim != 2 or not bank.numel():
                raise ValueError(f"Invalid AnomalyDINO memory bank in {path}")
            self.model = AnomalyDINOModel(encoder_name=meta["encoder"])
            self.model.memory_bank = bank
        elif path.is_file() and path.suffix == ".ckpt":
            from anomalib.models import AnomalyDINO

            # Lightning restores pickled training transforms. Only deploy trusted files.
            self.model = AnomalyDINO.load_from_checkpoint(
                path, map_location="cpu", weights_only=False
            )
        else:
            raise FileNotFoundError(f"Expected AnomalyDINO directory or .ckpt: {path}")
        self.model.to(device).eval()

    @torch.inference_mode()
    def classify(self, crop):
        if self.threshold is None:
            # Anomalib's Lightning module applies its own pre/post-processors.
            tensor = F.to_tensor(crop)
        else:
            padded = ImageOps.pad(crop, (self.size, self.size), color=(124, 116, 104))
            tensor = F.normalize(F.to_tensor(padded), [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        output = self.model(tensor.unsqueeze(0).to(self.device))
        score = output.pred_score.item()
        if not math.isfinite(score):
            raise ValueError("Non-finite AnomalyDINO score")
        if self.threshold is None:
            if output.pred_label is None or output.pred_label.item() not in (0, 1):
                raise ValueError("AnomalyDINO checkpoint requires a calibrated binary pred_label")
            return bool(output.pred_label.item()), score
        return score > self.threshold, score


def defect_name(value):
    return "_".join(value.casefold().split())


def defect_list(cfg, key, default):
    values = cfg.get(key, default)
    if not isinstance(values, list) or not all(isinstance(v, str) and v.strip() for v in values):
        raise ValueError(f"{key} must be a list of non-empty strings")
    return {defect_name(v) for v in values}


class JQ_C13SiPSMT2Inspection:
    def __init__(self):
        root = Path(__file__).parent
        self.configs = cfg = json.loads((root / "configs.json").read_text(encoding="utf-8-sig"))
        self.allowed_defects = defect_list(cfg, "ai_defect", ["*"])
        self.excluded_defects = defect_list(cfg, "exclude_machine_defects", [])
        self.view = cfg["view"]
        if self.view not in ("top", "side"):
            raise ValueError("view must be top or side")
        # Either XML slot may hold the requested light.
        self.required_views = ()
        self.rotation = cfg.get("rotate_clockwise", 0)
        if type(self.rotation) is not int or self.rotation not in (0, 90, 180, 270):
            raise ValueError("rotate_clockwise must be 0, 90, 180 or 270")
        tx, ty = cfg["center_tolerance"]
        if not (0 <= tx <= 0.5 and 0 <= ty <= 0.5):
            raise ValueError("center_tolerance values must be between 0 and 0.5")
        if not 0 < cfg["confidence"] <= 1:
            raise ValueError("confidence must be in (0, 1]")
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.weights = root / cfg["yolo_model_path"]
        self.routes = {}
        self.inspectors = {}
        for key, spec in cfg["components"].items():
            for name in (key, *spec["aliases"]):
                if name in self.routes:
                    raise ValueError(f"Duplicate component name: {name}")
                self.routes[name] = key
            self.inspectors[key] = DinoInspector(root / spec["anomaly_model_path"], self.device, key)

    def matches(self, component):
        # inspect_panel has already removed only the final board number.
        if component["comp_name"] not in self.routes:
            return False
        defect = defect_name(component["machine_defect"])
        return (defect not in self.excluded_defects
                and ("*" in self.allowed_defects or defect in self.allowed_defects))

    @cached_property
    def yolo(self):
        # Full-frame components do not require a detector.
        from ultralytics import YOLO

        if not self.weights.is_file():
            raise FileNotFoundError(self.weights)
        return YOLO(self.weights)

    @cached_property
    def class_ids(self):
        return {name: index for index, name in self.yolo.names.items()}

    def predict(self, data):
        key = self.routes[data["comp_name"]]
        target = self.configs["components"][key]["yolo_class"]
        paths = [data.get(slot) for slot in ("top", "side")]
        matches = {path for path in paths if path and
                   Path(path).stem.lower().endswith("_" + self.view)}
        if len(matches) != 1:
            Logger.warning("Expected one _%s image for %s, got paths=%s",
                           self.view, data["comp_name"], paths)
            return None
        path = matches.pop()
        with Image.open(path) as source:
            image = source.convert("RGB")
        original_size = image.size
        if self.rotation:
            image = image.rotate(-self.rotation, expand=True)
        Logger.debug("Input %s view=%s rotate_clockwise=%d size=%s -> %s",
                     path, self.view, self.rotation, original_size, image.size)
        box = None
        if target is not None:
            if target not in self.class_ids:
                raise ValueError(f"Missing YOLO class {target!r} in {self.weights}")
            class_id = self.class_ids[target]
            result = self.yolo.predict(
                source=image, conf=self.configs["confidence"], classes=[class_id],
                device=self.device, verbose=False,
            )[0]
            box = centered_box(result, self.configs["center_tolerance"])
            if box is None:
                return "NG", "OffCenter" if len(result.boxes) else "Missing"
            image = image.crop(box)

        dino = self.inspectors[key]
        anomalous, score = dino.classify(image)
        Logger.debug("AnomalyDINO %s model=%s box=%s score=%.6f threshold=%s",
                     path, key, box, score, dino.threshold)
        return ("NG", "Anomaly") if anomalous else ("OK", "OK")
