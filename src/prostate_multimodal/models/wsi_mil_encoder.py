"""
WSI MIL Encoder model.
"""
import torch
import torch.nn as nn
import torchvision.models as models

class WSIMilEncoder(nn.Module):
    """
    An attention-based MIL model for WSI bags of tiles.
    """
    def __init__(self, num_classes=1, tile_embedding_dim=512):
        """
        Args:
            num_classes (int): The number of output classes.
            tile_embedding_dim (int): The dimensionality of the tile embeddings.
        """
        super().__init__()

        # 1. Tile Encoder (ResNet-18)
        # Use a pre-trained ResNet-18 and remove the final classification layer
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.tile_encoder = nn.Sequential(*list(resnet.children())[:-1])
        # Freeze the tile encoder's weights
        for param in self.tile_encoder.parameters():
            param.requires_grad = False

        # 2. Attention Pooling
        self.attention = nn.Sequential(
            nn.Linear(tile_embedding_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

        # 3. Classifier
        self.classifier = nn.Sequential(
            nn.Linear(tile_embedding_dim, num_classes),
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        Args:
            x (Tensor): A tensor of shape (batch_size, num_tiles, C, H, W).
                        For simplicity, this implementation assumes a single bag (batch_size=1).
        """
        x = x.squeeze(0)  # Remove the batch dimension

        # Encode each tile
        with torch.no_grad():
            tile_embeddings = self.tile_encoder(x).view(x.size(0), -1)

        # Compute attention scores
        attention_scores = self.attention(tile_embeddings)
        attention_scores = torch.softmax(attention_scores, dim=0)

        # Apply attention to get the slide-level embedding
        slide_embedding = torch.sum(attention_scores * tile_embeddings, dim=0).unsqueeze(0)

        # Classify the slide-level embedding
        output = self.classifier(slide_embedding)

        return output
