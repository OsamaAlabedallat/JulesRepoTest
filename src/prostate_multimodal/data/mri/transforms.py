"""
MONAI transforms for MRI preprocessing and augmentation.
"""
from monai.transforms import (
    Compose,
    LoadImaged,
    AddChanneld,
    Spacingd,
    ScaleIntensityRanged,
    CropForegroundd,
    RandCropByPosNegLabeld,
    RandAffined,
    ToTensord,
)

def get_transforms(mode="train"):
    """
    Returns a MONAI Compose object of transforms for MRI data.
    """
    keys = ["image", "label"]
    if mode == "train":
        return Compose(
            [
                LoadImaged(keys=keys),
                AddChanneld(keys=keys),
                Spacingd(keys=keys, pixdim=(0.5, 0.5, 0.5), mode=("bilinear", "nearest")),
                ScaleIntensityRanged(
                    keys=["image"],
                    a_min=-175,
                    a_max=250,
                    b_min=0.0,
                    b_max=1.0,
                    clip=True,
                ),
                CropForegroundd(keys=keys, source_key="image"),
                RandCropByPosNegLabeld(
                    keys=keys,
                    label_key="label",
                    spatial_size=(96, 96, 96),
                    pos=1,
                    neg=1,
                    num_samples=4,
                    image_key="image",
                    image_threshold=0,
                ),
                RandAffined(
                    keys=keys,
                    mode=("bilinear", "nearest"),
                    prob=0.1,
                    spatial_size=(96, 96, 96),
                    rotate_range=(0, 0, 15),
                    scale_range=(0.1, 0.1, 0.1),
                ),
                ToTensord(keys=keys),
            ]
        )
    else: # "validation" or "test"
        return Compose(
            [
                LoadImaged(keys=keys),
                AddChanneld(keys=keys),
                Spacingd(keys=keys, pixdim=(0.5, 0.5, 0.5), mode=("bilinear", "nearest")),
                ScaleIntensityRanged(
                    keys=["image"],
                    a_min=-175,
                    a_max=250,
                    b_min=0.0,
                    b_max=1.0,
                    clip=True,
                ),
                CropForegroundd(keys=keys, source_key="image"),
                ToTensord(keys=keys),
            ]
        )
