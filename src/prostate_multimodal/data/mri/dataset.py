"""
MRI Dataset and Dataloading utilities.
"""
import torch
from torch.utils.data import Dataset

class MRIDataset(Dataset):
    """
    A PyTorch Dataset for loading mpMRI scans (NIfTI or DICOM).
    """
    def __init__(self, data, transforms=None):
        """
        Args:
            data (list): A list of dictionaries, where each dictionary
                         contains information about a single MRI study.
            transforms (callable, optional): Optional transform to be applied
                                             on a sample.
        """
        self.data = data
        self.transforms = transforms

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        # TODO: Implement loading of NIfTI or DICOM data
        # For now, returning a dummy tensor
        sample = {'image': torch.randn(4, 128, 128, 128), 'label': torch.randint(0, 2, (1,)).float()}


        if self.transforms:
            sample = self.transforms(sample)

        return sample
