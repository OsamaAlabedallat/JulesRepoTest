"""
Smoke test for the training and evaluation pipelines.
"""
import torch
from src.prostate_multimodal.train.train_unimodal import UnimodalLitModule
from src.prostate_multimodal.models.mri_encoder import MRIEncoder
from src.prostate_multimodal.eval.evaluate import main as evaluate_main
from omegaconf import OmegaConf

def test_smoke_training_and_evaluation():
    """
    A smoke test that runs one training step and one evaluation pass.
    """
    # 1. Create a synthetic mini-dataset
    # Using a simple dummy dataset for now
    class DummyDataset(torch.utils.data.Dataset):
        def __len__(self):
            return 4
        def __getitem__(self, idx):
            return {'image': torch.randn(4, 64, 64, 64), 'label': torch.randint(0, 2, (1,)).float()}

    train_loader = torch.utils.data.DataLoader(DummyDataset())

    # 2. Instantiate the model and Lightning module
    model = MRIEncoder(in_channels=4, out_channels=1)
    lit_module = UnimodalLitModule(model)

    # 3. Run one training step
    # We can do this by manually calling the training_step method
    # This avoids the overhead of the Trainer for a simple smoke test
    optimizer = lit_module.configure_optimizers()
    for batch in train_loader:
        optimizer.zero_grad()
        loss = lit_module.training_step(batch, 0)
        loss.backward()
        optimizer.step()
        break # Only one step

    # 4. Run the evaluation script
    # We can call the main function of the evaluation script with a dummy config
    # This will check that the script can run without errors
    # Note: The evaluate script currently uses dummy data, which is fine for a smoke test
    dummy_eval_config = OmegaConf.create({
        "checkpoint_path": "dummy.ckpt",
    })
    try:
        evaluate_main(dummy_eval_config)
    except Exception as e:
        # The evaluate script is expected to try to save a plot, which might fail
        # in some CI environments without a display. We can ignore that for now.
        if "no display name" not in str(e):
            raise e
