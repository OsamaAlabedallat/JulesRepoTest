"""
MRI Encoder model.
"""
import torch.nn as nn
from monai.networks.nets import DenseNet121

class MRIEncoder(nn.Module):
    """
    A 3D CNN for encoding MRI volumes.
    """
    def __init__(self, in_channels=4, out_channels=1, spatial_dims=3):
        """
        Args:
            in_channels (int): The number of input channels (e.g., 4 for T2, ADC, etc.).
            out_channels (int): The number of output channels (features).
            spatial_dims (int): The number of spatial dimensions (should be 3).
        """
        super().__init__()
        # Using DenseNet121 as the backbone, adapted for 3D
        self.model = DenseNet121(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
        )

    def forward(self, x):
        return self.model(x)
