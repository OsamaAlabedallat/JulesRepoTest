"""
Early fusion model.
"""
import torch
import torch.nn as nn
from ..mri_encoder import MRIEncoder
from ..wsi_mil_encoder import WSIMilEncoder

class EarlyFusionModel(nn.Module):
    """
    An early fusion model that concatenates MRI and WSI embeddings.
    """
    def __init__(self, mri_encoder: MRIEncoder, wsi_encoder: WSIMilEncoder, num_classes=1, embedding_dim=1024):
        """
        Args:
            mri_encoder (MRIEncoder): The MRI encoder model.
            wsi_encoder (WSIMilEncoder): The WSI MIL encoder model.
            num_classes (int): The number of output classes.
            embedding_dim (int): The combined dimensionality of the concatenated embeddings.
        """
        super().__init__()
        self.mri_encoder = mri_encoder
        self.wsi_encoder = wsi_encoder

        # Fusion layer
        self.fusion_layer = nn.Linear(embedding_dim * 2, embedding_dim)

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, num_classes),
            nn.Sigmoid()
        )

    def forward(self, mri_data, wsi_data):
        mri_embedding = self.mri_encoder(mri_data)
        wsi_embedding = self.wsi_encoder(wsi_data)

        # Concatenate embeddings
        fused_embedding = torch.cat([mri_embedding, wsi_embedding], dim=1)

        # Fusion and classification
        fused_embedding = self.fusion_layer(fused_embedding)
        output = self.classifier(fused_embedding)

        return output
