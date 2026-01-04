"""
WSI tiling utilities using OpenSlide.
"""
import openslide
import numpy as np
from typing import List, Tuple

class Tiler:
    """
    A class to handle WSI tiling.
    """
    def __init__(
        self,
        tile_size: int = 256,
        level: int = 0,
        background_threshold: float = 0.8,
        tissue_threshold: float = 0.1,
    ):
        """
        Args:
            tile_size (int): The size of the tiles to extract.
            level (int): The level of the WSI to extract tiles from.
            background_threshold (float): The threshold for filtering out background.
            tissue_threshold (float): The threshold for what is considered tissue.
        """
        self.tile_size = tile_size
        self.level = level
        self.background_threshold = background_threshold
        self.tissue_threshold = tissue_threshold

    def tile(self, slide_path: str) -> Tuple[List[np.ndarray], List[Tuple[int, int]]]:
        """
        Extracts tiles from a WSI.
        """
        slide = openslide.OpenSlide(slide_path)
        level_dims = slide.level_dimensions[self.level]

        tiles = []
        coords = []

        for x in range(0, level_dims[0], self.tile_size):
            for y in range(0, level_dims[1], self.tile_size):
                tile = slide.read_region((x, y), self.level, (self.tile_size, self.tile_size))
                tile_np = np.array(tile.convert("RGB"))

                if self.is_tissue(tile_np):
                    tiles.append(tile_np)
                    coords.append((x, y))

        return tiles, coords

    def is_tissue(self, tile: np.ndarray) -> bool:
        """
        Determines if a tile contains tissue.
        """
        # A simple heuristic: if the tile is not mostly background, it's tissue.
        # More sophisticated methods (e.g., Otsu's thresholding) can be used here.
        background_pixels = np.sum(tile > 240) / tile.size
        return background_pixels < self.background_threshold
