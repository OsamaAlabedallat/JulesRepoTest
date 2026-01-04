"""
Late fusion model that ensembles logits.
"""
import torch
import torch.nn as nn
from ..mri_encoder import MRIEncoder
from ..wsi_mil_encoder import WSIMilEncoder

class LateFusionModel(nn.Module):
    """
    A late fusion model that ensembles logits from unimodal predictions.
    """
    def __init__(self, mri_encoder: MRIEncoder, wsi_encoder: WSIMilEncoder, num_classes=1):
        """
        Args:
            mri_encoder (MRIEncoder): The MRI encoder model.
            wsi_encoder (WSIMilEncoder): The WSI MIL encoder model.
            num_classes (int): The number of output classes.
        """
        super().__init__()
        self.mri_encoder = mri_encoder
        self.wsi_encoder = wsi_encoder

        # Simple weighted average of logits
        self.fusion_weights = nn.Parameter(torch.ones(2))

    def forward(self, mri_data=None, wsi_data=None):
        """
        Forward pass can handle missing modalities.
        """
        mri_logits = None
        wsi_logits = None

        if mri_data is not None:
            mri_logits = self.mri_encoder(mri_data)
        if wsi_data is not None:
            wsi_logits = self.wsi_encoder(wsi_data)

        if mri_logits is not None and wsi_logits is not None:
            # Weighted average of logits
            fused_logits = (self.fusion_weights[0] * mri_logits + self.fusion_weights[1] * wsi_logits) / self.fusion_weights.sum()
        elif mri_logits is not None:
            fused_logits = mri_logits
        elif wsi_logits is not None:
            fused_logits = wsi_logits
        else:
            raise ValueError("At least one modality must be provided.")

        output = torch.sigmoid(fused_logits)
        return output
