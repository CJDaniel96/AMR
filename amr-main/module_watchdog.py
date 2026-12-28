from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from pathlib import Path
from libs.utils import Logger
from libs.utils import load_module
from datetime import datetime


path_reference = None
time_reference = datetime.now()


class FileHandler(FileSystemEventHandler):
    def __init__(self, modules, module_path, rlock) -> None:
        self.modules = modules
        self.module_path = module_path
        self.rlock = rlock
    
    def on_modified(self, event):
        global path_reference, time_reference
        if event.is_directory:
            return
        file_path = Path(event.src_path)
        if file_path.suffix not in ['.py', '.json', '.pt', '.pth']:
            return
        parts = file_path.parts
        time_now = datetime.now()
        for module_name in self.modules:
            if module_name in parts:
                if path_reference == str(file_path) and (time_now - time_reference).seconds < 1:
                    Logger.info(f"Detected change in {str(file_path)}")
                    self.rlock.acquire()
                    Logger.info(f"Reloading module {module_name}")
                    self.modules[module_name] = load_module(module_name, self.module_path)
                    self.rlock.release()
                    Logger.info(f"Module {module_name} reloaded")
                path_reference = str(file_path)
                time_reference = datetime.now()

                return


def watch_files(modules_dictary, modules, rlock):
    observer = Observer()
    for key in modules_dictary:
        module_folder = Path(modules_dictary[key]).parent
        observer.schedule(FileHandler(modules, modules_dictary[key], rlock), str(module_folder), recursive=True)

    observer.start()
    try:
        while True:
            pass
    except KeyboardInterrupt:
        observer.stop()
    observer.join()