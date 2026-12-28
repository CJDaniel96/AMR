import json
from pathlib import Path

import torch
from ultralytics import YOLO


class ZJ_ChipRC:
    """
    ZJ_ChipRC class for performing object detection using Ultralytics YOLO.

    Attributes:
        name (str): The name of the ZJ_ChipRC instance.
        configs (dict): The configuration parameters loaded from 'configs.json'.
        model (YOLO): The Ultralytics YOLO model for object detection.
        device (torch.device): The device on which the model is loaded.
    """
    required_views = ("side",)

    def __init__(self) -> None:
        """
        Initialize the ZJ_ChipRC instance.
        """
        self.name = 'ZJ_ChipRC'
        self.configs = self._get_configs()
        self.yolo_model_path = Path(__file__).parent / self.configs['yolo_model_path']
        if not self.yolo_model_path.is_file():
            raise FileNotFoundError(self.yolo_model_path)
        self.model = YOLO(self.yolo_model_path)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        
    def _get_configs(self):
        """
        Load configuration parameters from 'configs.json'.

        Returns:
            dict: The loaded configuration parameters.
        """
        configs_file = Path(__file__).parent / 'configs.json'
        with open(configs_file, 'r') as f:
            configs = json.load(f)
        return configs

    def yolo_predict(self, image_path): 
        """
        Perform YOLO object detection on an image.

        Args:
            image_path (str): Path to the input image.

        Returns:
            tuple: A tuple containing the prediction result ('OK' or 'NG') and the specific defect type.
        """
        result = self.model.predict(
            source=image_path, conf=0.25, device=self.device, verbose=False
        )[0]
        cls_list = {result.names[int(idx)] for idx in result.boxes.cls.tolist()}
        comp_name = Path(image_path).name.rsplit('@', 1)[-1].split('_')[0]
        if len(cls_list) == 1 and self.configs['ok_label'] in cls_list:
            return 'OK', 'OK'
        elif 'Missing' in cls_list:
            return 'NG', 'Missing'
        elif 'PartofComp' in cls_list:
            return 'NG', 'PartofComp'
        elif 'Particle' in cls_list:
            return 'NG', 'Particle'
        elif 'Shift' in cls_list:
            return 'NG', 'Shift'
        elif 'Billboard' in cls_list:
            return 'NG', 'Billboard'
        elif 'Flipover' in cls_list:
            if (comp_name in self.configs['pkg_type']['C0201']) or (comp_name in self.configs['pkg_type']['C01005']):
                return 'OK', 'Flipover'
            else:
                return 'NG', 'Flipover'
        else:
            return 'NG', 'Others'
                
    def predict(self, data):
        """
        Perform object detection prediction on input data.

        Args:
            data (dict): Input data containing the 'side' image path.

        Returns:
            tuple: A tuple containing the prediction result ('OK' or 'NG') and the specific defect type.
        """
        side = data["side"]
        answer = self.yolo_predict(side)

        return answer
