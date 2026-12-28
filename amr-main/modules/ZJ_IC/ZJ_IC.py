import torch
import json
from pathlib import Path
from PIL import Image
from torchvision import transforms
from torchvision.models import MobileNetV2
from torch.utils.data import DataLoader
from torch.nn import functional as F


class ZJ_IC:
    """
    ZJ_IC class for performing image classification using MobileNetV2.

    Attributes:
        name (str): The name of the ZJ_IC instance.
        configs (dict): The configuration parameters loaded from 'configs.json'.
        device (torch.device): The device on which the model is loaded.
        model (torch.nn.Module): The MobileNetV2 model for image classification.
    """
    def __init__(self) -> None:
        """
        Initialize the ZJ_IC instance.
        """
        self.name = 'ZJ_IC'
        self.configs = self._get_configs()
        self.cls_model_path = Path(__file__).parent / self.configs['cls_model_path']
        self.model = MobileNetV2(num_classes=self.configs['num_classes'])
        self.model.load_state_dict(torch.load(self.cls_model_path))
        self.model.cuda()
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
        
    def cls_predict(self, image_path):
        """
        Perform image classification on an image using the MobileNetV2 model.

        Args:
            image_path (str): Path to the input image.

        Returns:
            tuple: A tuple containing the classification result ('OK' or 'NG') and the specific defect type.
        """
        transform = transforms.Compose([
            transforms.Resize((224, 224)), 
            transforms.ToTensor(), 
            transforms.Normalize(
            mean=self.configs['mean'], 
            std=self.configs['std'])]
        )

        # Read image and run prepro
        image = Image.open(image_path).convert("RGB")
        image_tensor = transform(image)
        image_tensor = image_tensor.unsqueeze(0)
        image = DataLoader(
            image_tensor,
            batch_size=1,
            shuffle=False
        )
        for inputs in image:
            inputs = inputs.to(self.device)
            outputs = self.model(inputs)
            outputs = F.softmax(outputs, dim=1)
            p, preds = torch.max(outputs, 1)
        if self.configs['classes_name'][preds[0]]=='OK':
            return 'OK', 'OK'
        else:
            return 'NG', self.configs['classes_name']
        
    def predict(self, data):
        """
        Perform image classification prediction on input data.

        Args:
            data (dict): Input data containing the 'top' and 'side' image paths.

        Returns:
            tuple: A tuple containing the classification result ('OK' or 'NG') and the specific defect type.
        """
        top = data["top"]
        side = data["side"]
        
        result_top, defect_top = self.cls_predict(top)
        if result_top == 'OK':
            result_side, defect_side = self.cls_predict(side)
            if result_side == 'OK':
                return 'OK', 'OK'
            else:
                return result_side, defect_side
        else:
            return result_top, defect_top     