from pathlib import Path

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from libs.utils import Logger, load_module


class FileHandler(FileSystemEventHandler):
    def __init__(self, modules, name, module_path, lock):
        self.modules = modules
        self.name = name
        self.module_path = module_path
        self.lock = lock

    def on_any_event(self, event):
        if event.is_directory or event.event_type not in {"created", "modified", "moved"}:
            return
        path = Path(event.dest_path if event.event_type == "moved" else event.src_path)
        if path.suffix.lower() not in {".py", ".json", ".pt", ".pth", ".ckpt"}:
            return
        with self.lock:
            try:
                self.modules[self.name] = load_module(self.name, self.module_path)
            except Exception:
                Logger.exception(f"Reload failed for {self.name}, keeping previous model")
            else:
                Logger.info(f"Reloaded {self.name} after change to {path}")


def watch_files(paths, modules, lock):
    observer = Observer()
    for name, path in paths.items():
        handler = FileHandler(modules, name, path, lock)
        observer.schedule(handler, str(Path(path).parent), recursive=True)
    observer.start()
    try:
        observer.join()
    finally:
        observer.stop()
        observer.join()
