"""
Intermediate fusion model using a gated mechanism.
"""
import torch
import torch.nn as nn
from ..mri_encoder import MRIEncoder
from ..wsi_mil_encoder import WSIMilEncoder

class GatedFusion(nn.Module):
    """
    A gated fusion mechanism.
    """
    def __init__(self, embedding_dim=1024):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.Sigmoid()
        )

    def forward(self, mri_embedding, wsi_embedding):
        gate_input = torch.cat([mri_embedding, wsi_embedding], dim=1)
        gate_values = self.gate(gate_input)
        return gate_values * mri_embedding + (1 - gate_values) * wsi_embedding

class IntermediateFusionModel(nn.Module):
    """
    An intermediate fusion model that uses a gated mechanism.
    """
    def __init__(self, mri_encoder: MRIEncoder, wsi_encoder: WSIMilEncoder, num_classes=1, embedding_dim=1024):
        """
        Args:
            mri_encoder (MRIEncoder): The MRI encoder model.
            wsi_encoder (WSIMilEncoder): The WSI MIL encoder model.
            num_classes (int): The number of output classes.
            embedding_dim (int): The dimensionality of the embeddings.
        """
        super().__init__()
        self.mri_encoder = mri_encoder
        self.wsi_encoder = wsi_encoder
        self.fusion = GatedFusion(embedding_dim)

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, num_classes),
            nn.Sigmoid()
        )

    def forward(self, mri_data, wsi_data):
        mri_embedding = self.mri_encoder(mri_data)
        wsi_embedding = self.wsi_encoder(wsi_data)

        # Fuse embeddings
        fused_embedding = self.fusion(mri_embedding, wsi_embedding)

        # Classification
        output = self.classifier(fused_embedding)

        return output
