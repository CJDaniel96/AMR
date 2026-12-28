import logging
from importlib.machinery import SourceFileLoader
from pathlib import Path


class Logger:
    def __init__(self, debug_file='debug.log', name='main', level='DEBUG', format='[%(asctime)s] [%(levelname)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S') -> None:
        self.logger = logging.getLogger(name=name)
        self.logger.setLevel(self.getLevel(level))
        self.logger.propagate = False
        
        if self.logger.hasHandlers():
            self.logger.handlers.clear()
            
        self.file_logger = logging.FileHandler(debug_file, mode='a')
        self.file_logger.setLevel(self.getLevel(level))
        self.file_logger.setFormatter(logging.Formatter(format))

        self.stream_logger = logging.StreamHandler()
        self.stream_logger.setLevel(self.getLevel(level))
        self.stream_logger.setFormatter(logging.Formatter(format))

        self.logger.addHandler(self.file_logger)
        self.logger.addHandler(self.stream_logger)

    def getLevel(self, level_string):
        if level_string == 'DEBUG':
            return logging.DEBUG
        elif level_string == 'INFO':
            return logging.INFO
        elif level_string == 'WARN':
            return logging.WARN
        elif level_string == 'WARNING':
            return logging.WARNING
        elif level_string == 'ERROR':
            return logging.ERROR
        elif level_string == 'CRITICAL':
            return logging.CRITICAL

    @classmethod
    def debug(cls, messages):
        cls().logger.debug(messages)

    @classmethod
    def info(cls, messages):
        cls().logger.info(messages)

    @classmethod
    def warn(cls, messages):
        cls().logger.warn(messages)

    @classmethod
    def error(cls, messages):
        cls().logger.error(messages, exc_info=True)

    @classmethod
    def critical(cls, messages):
        cls().logger.critical(messages)


def output_ai_result_holly(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        f.write('')
        
def load_module(module_name, module_path):
    try:
        module = SourceFileLoader(module_name, module_path).load_module()
        return getattr(module, module_name)()
    except Exception as e:
        Logger.error(e)
        return None

def load_modules(modules_dictory):
    modules = {}
    for name in modules_dictory:
        modules[name] = load_module(name, modules_dictory[name])
    return modules