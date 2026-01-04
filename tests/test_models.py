"""
Tests for model forward pass shapes.
"""
import torch
from src.prostate_multimodal.models.mri_encoder import MRIEncoder
from src.prostate_multimodal.models.wsi_mil_encoder import WSIMilEncoder
from src.prostate_multimodal.models.fusion.early_fusion import EarlyFusionModel
from src.prostate_multimodal.models.fusion.intermediate_fusion import IntermediateFusionModel
from src.prostate_multimodal.models.fusion.late_fusion import LateFusionModel

def test_mri_encoder_shape():
    """
    Tests the output shape of the MRI encoder.
    """
    model = MRIEncoder(in_channels=4, out_channels=1)
    # Create a dummy input tensor: (batch_size, channels, depth, height, width)
    dummy_input = torch.randn(1, 4, 128, 128, 128)
    output = model(dummy_input)
    # The output shape will depend on the DenseNet architecture, but for a classification
    # task, it should be (batch_size, num_features) before the final classification layer.
    # Since the dummy model has out_channels=1, the output should be (1, 1).
    assert output.shape == (1, 1), f"Unexpected output shape: {output.shape}"

def test_wsi_mil_encoder_shape():
    """
    Tests the output shape of the WSI MIL encoder.
    """
    model = WSIMilEncoder(num_classes=1)
    # Create a dummy input tensor: (batch_size, num_tiles, channels, height, width)
    dummy_input = torch.randn(1, 100, 3, 256, 256) # 1 bag of 100 tiles
    output = model(dummy_input)
    assert output.shape == (1, 1), f"Unexpected output shape: {output.shape}"

def test_fusion_model_shapes():
    """
    Tests the output shape of the fusion models.
    """
    mri_encoder = MRIEncoder(in_channels=4, out_channels=1024)
    wsi_encoder = WSIMilEncoder(num_classes=1024)

    # Dummy inputs
    dummy_mri = torch.randn(1, 4, 128, 128, 128)
    dummy_wsi = torch.randn(1, 100, 3, 256, 256)

    # Early Fusion
    early_fusion_model = EarlyFusionModel(mri_encoder, wsi_encoder, num_classes=1)
    output = early_fusion_model(dummy_mri, dummy_wsi)
    assert output.shape == (1, 1), f"Early fusion model shape mismatch: {output.shape}"

    # Intermediate Fusion
    intermediate_fusion_model = IntermediateFusionModel(mri_encoder, wsi_encoder, num_classes=1)
    output = intermediate_fusion_model(dummy_mri, dummy_wsi)
    assert output.shape == (1, 1), f"Intermediate fusion model shape mismatch: {output.shape}"

    # Late Fusion
    # For late fusion, the encoders need to output the final prediction
    mri_encoder_late = MRIEncoder(in_channels=4, out_channels=1)
    wsi_encoder_late = WSIMilEncoder(num_classes=1)
    late_fusion_model = LateFusionModel(mri_encoder_late, wsi_encoder_late, num_classes=1)
    output = late_fusion_model(dummy_mri, dummy_wsi)
    assert output.shape == (1, 1), f"Late fusion model shape mismatch: {output.shape}"
