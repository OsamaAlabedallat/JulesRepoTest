"""
CLI for training multimodal models.
"""
import hydra
from omegaconf import DictConfig
import pytorch_lightning as pl
from pytorch_lightning.loggers import MLFlowLogger
from ..models.mri_encoder import MRIEncoder
from ..models.wsi_mil_encoder import WSIMilEncoder
from ..models.fusion.early_fusion import EarlyFusionModel
from ..models.fusion.intermediate_fusion import IntermediateFusionModel
from ..models.fusion.late_fusion import LateFusionModel
from ..data.pairing import pair_data # This is a placeholder
import torch

class MultimodalLitModule(pl.LightningModule):
    def __init__(self, model, learning_rate=1e-4):
        super().__init__()
        self.model = model
        self.learning_rate = learning_rate
        self.criterion = torch.nn.BCELoss()

    def forward(self, mri_data, wsi_data):
        return self.model(mri_data, wsi_data)

    def training_step(self, batch, batch_idx):
        mri_data, wsi_data, y = batch['mri'], batch['wsi'], batch['label']
        y_hat = self(mri_data, wsi_data)
        loss = self.criterion(y_hat, y)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        mri_data, wsi_data, y = batch['mri'], batch['wsi'], batch['label']
        y_hat = self(mri_data, wsi_data)
        loss = self.criterion(y_hat, y)
        self.log("val_loss", loss)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)

@hydra.main(config_path="../config", config_name="train_multimodal", version_base=None)
def main(cfg: DictConfig):
    mri_encoder = MRIEncoder()
    wsi_encoder = WSIMilEncoder()

    if cfg.fusion == "early":
        model = EarlyFusionModel(mri_encoder, wsi_encoder)
    elif cfg.fusion == "intermediate":
        model = IntermediateFusionModel(mri_encoder, wsi_encoder)
    elif cfg.fusion == "late":
        model = LateFusionModel(mri_encoder, wsi_encoder)
    else:
        raise ValueError(f"Unknown fusion type: {cfg.fusion}")

    lit_module = MultimodalLitModule(model, learning_rate=cfg.learning_rate)

    # TODO: Replace with actual data loading
    # train_dataset = PairedDataset(...)
    # val_dataset = PairedDataset(...)
    # train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=cfg.batch_size)
    # val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=cfg.batch_size)

    logger = MLFlowLogger(
        experiment_name=cfg.mlflow.experiment_name,
        tracking_uri=cfg.mlflow.tracking_uri
    )

    trainer = pl.Trainer(
        max_epochs=cfg.max_epochs,
        logger=logger,
        # TODO: Add checkpointing
    )
    # trainer.fit(lit_module, train_loader, val_loader) # Placeholder

if __name__ == "__main__":
    main()
