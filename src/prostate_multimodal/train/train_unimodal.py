"""
CLI for training unimodal models.
"""
import hydra
from omegaconf import DictConfig
import pytorch_lightning as pl
from pytorch_lightning.loggers import MLFlowLogger
from ..models.mri_encoder import MRIEncoder
from ..models.wsi_mil_encoder import WSIMilEncoder
from ..data.mri.dataset import MRIDataset
from ..data.wsi.dataset import WSIDataset
import torch

class UnimodalLitModule(pl.LightningModule):
    def __init__(self, model, learning_rate=1e-4):
        super().__init__()
        self.model = model
        self.learning_rate = learning_rate
        self.criterion = torch.nn.BCEWithLogitsLoss()

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch['image'], batch['label']
        y_hat = self(x)
        loss = self.criterion(y_hat, y)
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch['image'], batch['label']
        y_hat = self(x)
        loss = self.criterion(y_hat, y)
        self.log("val_loss", loss)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.learning_rate)

@hydra.main(config_path="../config", config_name="train_unimodal", version_base=None)
def main(cfg: DictConfig):
    if cfg.modality == "mri":
        model = MRIEncoder()
        # TODO: Replace with actual data loading
        train_dataset = MRIDataset(data=[])
        val_dataset = MRIDataset(data=[])
    elif cfg.modality == "wsi":
        model = WSIMilEncoder()
        # TODO: Replace with actual data loading
        train_dataset = WSIDataset(data=[])
        val_dataset = WSIDataset(data=[])
    else:
        raise ValueError(f"Unknown modality: {cfg.modality}")

    lit_module = UnimodalLitModule(model, learning_rate=cfg.learning_rate)

    # TODO: Replace with actual DataLoaders
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=cfg.batch_size)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=cfg.batch_size)

    logger = MLFlowLogger(
        experiment_name=cfg.mlflow.experiment_name,
        tracking_uri=cfg.mlflow.tracking_uri
    )

    trainer = pl.Trainer(
        max_epochs=cfg.max_epochs,
        logger=logger,
        # TODO: Add checkpointing
    )
    trainer.fit(lit_module, train_loader, val_loader)

if __name__ == "__main__":
    main()
