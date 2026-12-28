import logging
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


Logger = logging.getLogger("amr")


def configure_logging(debug):
    logging.basicConfig(
        level=logging.DEBUG if debug else logging.INFO,
        format="[%(asctime)s] [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler("debug.log", encoding="utf-8"), logging.StreamHandler()],
    )


def output_ai_result_holly(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def load_module(name, path):
    spec = spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {path}")
    module = module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        return getattr(module, name)()
    except BaseException:
        if previous is None:
            del sys.modules[name]
        else:
            sys.modules[name] = previous
        raise


def load_modules(paths):
    return {name: load_module(name, path) for name, path in paths.items()}
