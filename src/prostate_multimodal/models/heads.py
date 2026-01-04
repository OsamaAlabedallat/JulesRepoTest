"""
Prediction heads for classification.
"""
import torch.nn as nn

class ClassificationHead(nn.Module):
    """
    A simple classification head.
    """
    def __init__(self, in_features, num_classes=1):
        """
        Args:
            in_features (int): The number of input features.
            num_classes (int): The number of output classes.
        """
        super().__init__()
        self.fc = nn.Linear(in_features, num_classes)
        self.activation = nn.Sigmoid() if num_classes == 1 else nn.Softmax(dim=1)

    def forward(self, x):
        x = self.fc(x)
        x = self.activation(x)
        return x
