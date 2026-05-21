import os
import torch
from torch import nn
import json
from config import Config

from torch import nn

from torch import nn

class PlantDiseaseModel(nn.Module):
    def __init__(self, image_shape, out_features):
        super(PlantDiseaseModel, self).__init__()
        self.convolutional_layers = nn.Sequential(
            nn.Conv2d(image_shape[0], 16, 3),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(),
            nn.MaxPool2d(3),
            nn.Conv2d(16, 32, 3),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(),
            nn.MaxPool2d(3),
            nn.Conv2d(32, 64, 3),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(),
            nn.MaxPool2d(3),
            nn.Conv2d(64, 128, 3),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(),
            nn.MaxPool2d(3)
        )
        
        self.intermediate_layer = nn.Flatten()
        
        # calculate the size of the output after the convolution 
        # (image_size - kernel_size + 2*padding) // stride + 1
        size = (image_shape[1] - 3) // 1 + 1
        size = (size - 3) // 3 + 1
        size = (size - 3) // 1 + 1
        size = (size - 3) // 3 + 1
        size = (size - 3) // 1 + 1
        size = (size - 3) // 3 + 1
        size = (size - 3) // 1 + 1
        size = (size - 3) // 3 + 1
        
        if size < 1:
            raise ValueError('Imagem muito pequena')

        self.linear_layers = nn.Sequential(
            nn.Linear(size * size * 128, 1024),
            nn.LeakyReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 256),
            nn.LeakyReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 64),
            nn.LeakyReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, out_features)
        )
        
    def forward(self, x):
        return self.linear_layers(self.intermediate_layer(self.convolutional_layers(x)))

def load_model(plant_name):
    models_dir = Config.MODEL_PATH
    
    model_dir = os.path.join(models_dir, plant_name)
    model_path = os.path.join(model_dir, f"{plant_name}.pt")
    classes_path = os.path.join(model_dir, "classes.json")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model for {plant_name} not found at {model_path}")
    
    if os.path.exists(classes_path):
        with open(classes_path, 'r') as f:
            classes = json.load(f)
    else:
        classes = ["healthy", "diseased"]
    
    num_classes = len(classes)
    model = PlantDiseaseModel(image_shape=(3, *Config.IMAGE_SIZE), out_features=num_classes)
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    
    return model, classes