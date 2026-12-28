import json
import os
import sys
import time
import re
from threading import Thread, RLock
from queue import Queue
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from pathlib import Path
from xml.etree import ElementTree as et
from tendo import singleton
from libs.utils import Logger, output_ai_result_holly, load_modules
from module_watchdog import watch_files
from collections.abc import Callable, Iterable, Mapping
from typing import Any


me = singleton.SingleInstance()

modules = None
module_dictary = None


class FileHandler(FileSystemEventHandler):
    """
    FileSystemEventHandler for monitoring file modifications.

    Attributes:
        file_queue (Queue): A queue to store modified file paths.
    """
    def __init__(self, file_queue: Queue):
        """
        Initialize the FileHandler.

        Args:
            file_queue (Queue): A queue to store modified file paths.
        """
        self.file_queue = file_queue
        
    def on_created(self, event):
        """
        Event handler for file modification.

        Args:
            event: The created event.
        """
        if event.is_directory:
            return
        time.sleep(1)
        file_path = Path(event.src_path)
        file_name = file_path.name
        
        file_name_match = re.search(r'\d{14}_\w*\.xml', file_name)
        if file_name_match:
            for i in range(6):
                try:
                    tree = et.parse(file_path)
                    _ = tree.getroot()
                    self.file_queue.put(file_path)
                    
                    return
                except et.ParseError:
                    if i != 6:
                        time.sleep(0.5)
                        continue
                    else:
                        return 
                except FileNotFoundError:
                    return


class AMR(Thread):
    """
    Automated Machine Recognition class for processing XML files and performing AI inference.

    Attributes:
        name (str): The name of the AMR instance.
        configs (dict): The configuration parameters loaded from 'configs.json'.
        input_xml_folder (Path): Path to the input XML folder.
        sfctemp_folder (Path): Path to the sfctemp folder.
        panel_folder (Path): Path to the panel folder.
        ai_result_folder (Path): Path to the AI result folder.
        output_xml_folder (Path): Path to the output XML folder.
        ai_result_backup_folder (Path): Path to the AI result backup folder.
        site (str): Site information.
        modules (list): List of loaded AI modules.
        debug_mode (bool): Debug mode flag.
    """
    def __init__(self, rlock, group: None = None, target: Callable[..., object] | None = None, name: str | None = None, args: Iterable[Any] = ..., kwargs: Mapping[str, Any] | None = None, *, daemon: bool | None = None) -> None:
        """
        Initialize the AMR instance.
        """
        super().__init__(group, target, name, args, kwargs, daemon=daemon)
        global modules, module_dictary
        self.name = 'AMR'
        self.configs = self._get_configs()
        self.input_xml_folder = Path(self.configs['folder_path']['input_xml_folder'])
        self.sfctemp_folder = Path(self.configs['folder_path']['sfctemp_folder'])
        self.panel_folder = Path(self.configs['folder_path']['panel_folder'])
        self.ai_result_folder = Path(self.configs['folder_path']['ai_result_folder'])
        self.output_xml_folder = Path(self.configs['folder_path']['output_xml_folder'])
        self.output_xml_folder.mkdir(parents=True, exist_ok=True)
        self.ai_result_backup_folder = Path(self.configs['folder_path']['ai_result_backup_folder'])
        self.site = self.configs['site_info']['site']
        module_dictary = self.configs['site_info']['modules']
        modules = load_modules(module_dictary)
        self.modules = modules
        self.debug_mode = self.configs['settings']['debug_mode']
        
        self.rlock = rlock

    def _get_configs(self):
        """
        Load configuration parameters from 'configs.json'.

        Returns:
            dict: The loaded configuration parameters.
        """
        with open('configs.json', 'r') as f:
            configs = json.load(f)

        return configs
    
    def _check_xml(self, xml_file):
        """
        Check if the XML file is valid.

        Args:
            xml_file (str): Path to the XML file.

        Returns:
            bool: True if the XML file is valid, False otherwise.
        """
        for i in range(6):
            try:
                tree = et.parse(xml_file)
                _ = tree.getroot()
                return True
            except et.ParseError:
                if i != 6:
                    time.sleep(0.5)
                    continue
                else:
                    return False
            except FileNotFoundError:
                return False
    
    def _check_exist_xml(self, file_queue: Queue):
        """
        Check for existing and valid XML files and add them to the file queue.

        Args:
            file_queue (Queue): A queue to store XML file paths.
        """
        xmls = sorted(self.input_xml_folder.glob('*.xml'))

        for xml in xmls:
            if xml and xml.exists() and self._check_xml(xml):
                file_queue.put(xml)

    def _inference(self, component: dict):
        """
        Perform AI inference on a component using loaded AI modules.

        Args:
            component (dict): Information about the component.
        """
        for model_name in self.modules:
            pkg_type_config = self.modules[model_name].configs['pkg_type']
            ai_defect_type_config = self.modules[model_name].configs['ai_defect']
            if component['part_no'] in pkg_type_config.keys() and component['machine_defect'] in ai_defect_type_config:
                component['ai_result'], component['ai_defect'] = self.modules[model_name].predict(component)
                component['is_covered'] = 'True'
                component['part_no'] = model_name.split('_', 1)[-1]

                Logger.info(
                    f'\n'
                    f'Image Name: \n'
                    f'TOP:  {Path(component["top"]).name}\n'
                    f'SIDE: {Path(component["side"]).name}\n'
                    f'Model:{model_name}\n'
                    f'PartNo:{component["part_no"]}\n'
                    f'AI_result:{component["ai_result"]}\n'
                    f'AI_Defect:{component["ai_defect"]}\n'
                )
                
                return

    def _get_xml_tree(self, xml_file: str):
        """
        Get the XML tree from an XML file.

        Args:
            xml_file (str): Path to the XML file.

        Returns:
            ElementTree: The XML tree.
        """
        try:
            tree = et.parse(xml_file)
        except et.ParseError as e:
            print('XML error:', e)
            return None
        except FileNotFoundError as e:
            print('File not found:', e)
            return None

        return tree

    def _parse_xml(self, tree: et.ElementTree):
        """
        Parse XML and extract component parameters.

        Args:
            tree (ElementTree): The XML tree.

        Returns:
            list: List of dictionaries containing component parameters.
        """
        components_params = []

        product_name = tree.getroot().get('cModel')

        for component in tree.iter(tag='Component'):
            comp_string = component.attrib['CompName']
            comp_name, comp_name_no = comp_string.split('_')
            part_no = component.attrib['PartNo']
            images = component.findall('.//Image')
            machine_defect = component.attrib['MachineDefect']

            for image in images:
                image_top = self.sfctemp_folder.joinpath(image.attrib['PicPath1'])
                image_side = self.sfctemp_folder.joinpath(image.attrib['PicPath2'])
                params = {
                    'top': str(image_top), 
                    'side': str(image_side), 
                    'comp_name': comp_name, 
                    'comp_name_no': comp_name_no,
                    'part_no': part_no,
                    'machine_defect': machine_defect, 
                    'ai_result': 'NG', 
                    'ai_defect': 'AI_NC',
                    'is_covered': 'False',
                    'product_name': product_name
                }
                components_params.append(params)
            
        return components_params

    def _modify_xml(self, tree: et.ElementTree, components_params: list):
        """
        Modify the XML tree based on the AI inference results.

        Args:
            tree (ElementTree): The XML tree.
            components_params (list): List of dictionaries containing AI results.
        """
        for component, params in zip(tree.iter(tag='Component'), components_params):
            windows = component.findall('Window')

            for window in windows:
                if window.attrib['PicPath1'] in params['top'] or window.attrib['PicPath2'] in params['side']:
                    window.attrib['AI_result'] = params['ai_result']
            component.attrib['AI_result'] = params['ai_result']
            component.attrib['AI_Defect'] = params['ai_defect']
            component.attrib['is_covered'] = params['is_covered']
            component.attrib['Group_type'] = params['part_no']

    def _progress(self, xml_file: Path):
        """
        Perform AI processing on an XML file.

        Args:
            xml_file (Path): Path to the XML file.
        """
        Logger.info('AI Start')

        inference_start_time = time.time()

        panel_sn = xml_file.name.split('_')[1]
        xml_tree = self._get_xml_tree(str(xml_file))
        if xml_tree:
            components_params = self._parse_xml(xml_tree)

            for params in components_params:
                self._inference(params)
                ai_result_output_txt = self.ai_result_folder.joinpath( 
                    panel_sn, 
                    f'{params["comp_name"]}@{params["comp_name_no"]}_side_{params["ai_result"]}.txt'
                )
                output_ai_result_holly(str(ai_result_output_txt))
            self._modify_xml(xml_tree, components_params)

            output_end_txt = self.panel_folder.joinpath(f'{panel_sn}.txt')
            output_ai_result_holly(str(output_end_txt))
            output_normalization_xml = self.output_xml_folder.joinpath(xml_file.name)
            xml_tree.write(str(output_normalization_xml))
            os.remove(str(xml_file))

        inference_end_time = time.time()
        inference_execution_time = inference_end_time - inference_start_time
        if self.debug_mode:
            Logger.debug(f'data: {xml_file.stem} inference spend:{inference_execution_time}')
            Logger.debug('AI End')
            
        time.sleep(1)
            
    def run(self):
        """
        Run the AI processing loop.
        """
        Logger.info('AI Working')
        
        queue = Queue()
        handler = FileHandler(queue)
        observer = Observer()
        observer.schedule(handler, self.input_xml_folder, recursive=False)
        observer.start()
        
        try:
            self._check_exist_xml(queue)
            while True:
                if not queue.empty():
                    self.rlock.acquire()
                    xml_file = queue.get()
                    Logger.info(f'AI Inference {xml_file.stem}')
                    self._progress(xml_file)
                    self.rlock.release()
                time.sleep(1)
        except KeyboardInterrupt:
            observer.stop()
        except Exception as e:
            exc_type, _, exc_tb = sys.exc_info()
            fname = os.path.split(exc_tb.tb_frame.f_code.co_filename)[1]
            Logger.error(f'AI Error: {exc_type}, {fname}, Line: {exc_tb.tb_lineno}, Error Message: {e}')
            observer.stop()

        observer.join()
        
class ModuleWatchdog(Thread):
    """
    Watchdog for monitoring AI module changes.

    Attributes:
        modules (dict): Dictionary of loaded AI modules.
    """
    def __init__(self, lock, group: None = None, target: Callable[..., object] | None = None, name: str | None = None, args: Iterable[Any] = ..., kwargs: Mapping[str, Any] | None = None, *, daemon: bool | None = None):
        """
        Initialize the ModuleWatchdog.
        """
        super().__init__(group, target, name, args, kwargs, daemon=daemon)
        global modules, module_dictary
        self.lock = lock
        self.modules = modules
        self.module_dictary = module_dictary

    def run(self):
        """
        Run the AI module watchdog.
        """
        Logger.info('Module Watchdog Working')
        watch_files(self.module_dictary, self.modules, self.lock)


def main():
    """
    Main function to run the AMR system.
    """
    rlock = RLock()
    
    amr = AMR(rlock)
    amr.daemon = True
    amr.start()
    
    module_watchdog = ModuleWatchdog(rlock)
    module_watchdog.daemon = True
    module_watchdog.start()
    
    while True:
        if not amr.is_alive() or not module_watchdog.is_alive():
            sys.exit(0)


if __name__ == '__main__':
    main()