import json
import re
import time
from pathlib import Path
from queue import Empty, Queue
from threading import RLock, Thread
from uuid import uuid4
from xml.etree import ElementTree as et

from tendo import singleton
from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from libs.panel import identifier, inspect_panel
from libs.utils import Logger, configure_logging, load_modules, output_ai_result_holly
from module_watchdog import watch_files

XML_NAME = re.compile(r"\d{14}_(.+)\.xml", re.IGNORECASE)


class FileHandler(FileSystemEventHandler):
    def __init__(self, queue):
        self.queue = queue

    def enqueue(self, path):
        path = Path(path)
        if XML_NAME.fullmatch(path.name):
            self.queue.put(path)

    def on_created(self, event):
        if not event.is_directory:
            self.enqueue(event.src_path)

    def on_moved(self, event):
        if not event.is_directory:
            self.enqueue(event.dest_path)


def read_xml(path):
    for attempt in range(6):
        try:
            return et.parse(path)
        except (et.ParseError, PermissionError):
            if attempt == 5:
                raise
            time.sleep(0.5)


def publish_xml(tree, destination):
    temporary = destination.with_name(f".amr-{uuid4().hex}.tmp")
    try:
        tree.write(temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


class AMR(Thread):
    def __init__(self, configs):
        super().__init__(name="AMR", daemon=True)
        folders = configs["folder_path"]
        self.input_xml_folder = Path(folders["input_xml_folder"])
        self.sfctemp_folder = Path(folders["sfctemp_folder"])
        self.panel_folder = Path(folders["panel_folder"])
        self.ai_result_folder = Path(folders["ai_result_folder"])
        self.output_xml_folder = Path(folders["output_xml_folder"])
        if self.input_xml_folder.resolve() == self.output_xml_folder.resolve():
            raise ValueError("XML input and output must be separate folders")
        self.output_xml_folder.mkdir(parents=True, exist_ok=True)
        self.module_paths = configs["site_info"]["modules"]
        self.modules = load_modules(self.module_paths)
        self.debug_mode = configs["settings"]["debug_mode"]
        self.rlock = RLock()

    def _inference(self, component):
        for name, model in self.modules.items():
            matches = getattr(model, "matches", None)
            if matches is not None:
                if not matches(component):
                    continue
            elif (component["part_no"] not in model.configs["pkg_type"]
                    or component["machine_defect"] not in model.configs["ai_defect"]):
                continue
            required = getattr(model, "required_views", ("top", "side"))
            if any(not component[view] for view in required):
                Logger.warning(f"Missing required view for {name}: {component['comp_name']}")
                return
            prediction = model.predict(component)
            if prediction is None:
                # The module could not identify the required input. Preserve AI_NC.
                return
            result, defect = prediction
            if result not in ("OK", "NG") or not isinstance(defect, str):
                raise ValueError(f"Invalid prediction from {name}: {(result, defect)}")
            component.update(ai_result=result, ai_defect=defect, is_covered="True",
                             part_no=name.split("_", 1)[-1])
            Logger.info(f"{name} {component['top']} {component['side']}: {result} {defect}")
            return

    def _progress(self, xml_file):
        started = time.monotonic()
        barcode = XML_NAME.fullmatch(xml_file.name).group(1)
        panel_sn = identifier(re.sub(r"_[TB]$", "", barcode, flags=re.IGNORECASE))
        tree = read_xml(xml_file)
        markers = inspect_panel(tree, self.sfctemp_folder, self._inference)
        publish_xml(tree, self.output_xml_folder / xml_file.name)
        for marker in markers:
            output_ai_result_holly(self.ai_result_folder / panel_sn / marker)
        output_ai_result_holly(self.panel_folder / f"{panel_sn}.txt")
        xml_file.unlink()
        if self.debug_mode:
            Logger.debug(f"{xml_file.stem} inference time: {time.monotonic() - started:.3f}s")

    def _process_one(self, path):
        try:
            with self.rlock:
                if path.is_file():  # Startup scan and observer may see the same file.
                    self._progress(path)
        except Exception:
            Logger.exception(f"Processing failed, check input before retry: {path}")

    def run(self):
        queue = Queue()
        handler = FileHandler(queue)
        observer = Observer()
        observer.schedule(handler, str(self.input_xml_folder), recursive=False)
        observer.start()
        try:
            for path in sorted(self.input_xml_folder.iterdir()):
                handler.enqueue(path)
            while observer.is_alive():
                try:
                    path = queue.get(timeout=1)
                except Empty:
                    continue
                self._process_one(path)
        finally:
            observer.stop()
            observer.join()


def main():
    instance = singleton.SingleInstance()
    with Path(__file__).with_name("configs.json").open(encoding="utf-8-sig") as stream:
        configs = json.load(stream)
    configure_logging(configs["settings"]["debug_mode"])
    amr = AMR(configs)
    watcher = Thread(target=watch_files, args=(amr.module_paths, amr.modules, amr.rlock),
                     name="ModuleWatchdog", daemon=True)
    amr.start()
    watcher.start()
    while amr.is_alive() and watcher.is_alive():
        amr.join(timeout=1)
    raise SystemExit("AMR worker stopped unexpectedly")


if __name__ == "__main__":
    main()
