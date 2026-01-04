"""
Transforms for WSI data.
"""
from torchvision import transforms

def get_transforms(mode="train"):
    """
    Returns a torchvision Compose object of transforms for WSI tiles.
    """
    if mode == "train":
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
            # TODO: Add stain normalization placeholder
        ])
    else: # "validation" or "test"
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
