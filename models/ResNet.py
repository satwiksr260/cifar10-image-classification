import torch
import torch.nn as nn
import torchvision.models as models

class ResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = models.resnet18(weights = models.ResNet18_Weights.DEFAULT)
        
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.fc = nn.Linear(self.model.fc.in_features,10)


    def forward(self,x):
        return self.model(x)

    