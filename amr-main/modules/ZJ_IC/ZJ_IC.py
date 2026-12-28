import torch
import json
from pathlib import Path
from PIL import Image
from torchvision import transforms
from torchvision.models import MobileNetV2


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
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model.load_state_dict(torch.load(self.cls_model_path, map_location="cpu"))
        self.model.to(self.device).eval()
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=self.configs["mean"], std=self.configs["std"]),
        ])

    @torch.inference_mode()
    def cls_predict(self, image_path):
        with Image.open(image_path) as image:
            inputs = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        index = self.model(inputs).argmax(dim=1).item()
        label = self.configs["classes_name"][index]
        return ("OK" if label == "OK" else "NG"), label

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

    required_views = ("top", "side")

    def predict(self, data):
        top = self.cls_predict(data["top"])
        return self.cls_predict(data["side"]) if top[0] == "OK" else top
