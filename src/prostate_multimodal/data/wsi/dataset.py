"""
WSI Dataset for MIL.
"""
import torch
from torch.utils.data import Dataset
from .tiling import Tiler
import json

class WSIDataset(Dataset):
    """
    A PyTorch Dataset for loading WSI tiles for MIL.
    """
    def __init__(self, data, transforms=None, cache_dir="./cache"):
        """
        Args:
            data (list): A list of dictionaries, where each dictionary
                         contains information about a single WSI.
            transforms (callable, optional): Optional transform to be applied
                                             on a sample.
            cache_dir (str): The directory to cache tile coordinates.
        """
        self.data = data
        self.transforms = transforms
        self.tiler = Tiler()
        self.cache_dir = cache_dir

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        slide_path = self.data[idx]["slide_path"]
        slide_id = self.data[idx]["slide_id"]
        label = self.data[idx]["label"]

        # Check for cached coordinates
        coord_cache_path = f"{self.cache_dir}/{slide_id}_coords.json"
        try:
            with open(coord_cache_path, "r") as f:
                coords = json.load(f)
            # This is a placeholder for loading tiles from coordinates
            tiles = [torch.randn(3, 256, 256) for _ in coords] # Placeholder
        except FileNotFoundError:
            # If not cached, tile the WSI and cache the coordinates
            tiles, coords = self.tiler.tile(slide_path)
            with open(coord_cache_path, "w") as f:
                json.dump(coords, f)
            tiles = [torch.from_numpy(tile).permute(2, 0, 1) for tile in tiles] # Convert to tensor

        sample = {'tiles': tiles, 'label': torch.tensor(label).float()}

        if self.transforms:
            sample = self.transforms(sample)

        return sample
