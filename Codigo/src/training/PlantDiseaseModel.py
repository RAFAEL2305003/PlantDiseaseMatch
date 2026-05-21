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