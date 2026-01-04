"""
Tests for WSI tiling and coordinate caching.
"""
import json
import os
from unittest.mock import patch, MagicMock
from src.prostate_multimodal.data.wsi.tiling import Tiler
from src.prostate_multimodal.data.wsi.dataset import WSIDataset

@patch('openslide.OpenSlide')
def test_wsi_tiling_coordinate_caching(mock_openslide):
    """
    Tests that WSI tile coordinates are cached and loaded correctly.
    """
    # Mock the OpenSlide object
    mock_slide = MagicMock()
    mock_slide.level_dimensions = [(1024, 1024)]
    # Create a dummy tile
    dummy_tile = MagicMock()
    dummy_tile.convert.return_value = MagicMock()
    mock_slide.read_region.return_value = dummy_tile
    mock_openslide.return_value = mock_slide

    # Set up a dummy dataset and cache
    cache_dir = "./test_cache"
    os.makedirs(cache_dir, exist_ok=True)

    dummy_data = [
        {"slide_path": "dummy_slide.svs", "slide_id": "slide1", "label": 0}
    ]

    # Create a dataset instance, which should trigger tiling and caching
    dataset = WSIDataset(dummy_data, cache_dir=cache_dir)
    # This will call __getitem__ which contains the caching logic
    _ = dataset[0]

    # Check that the cache file was created
    cache_file = os.path.join(cache_dir, "slide1_coords.json")
    assert os.path.exists(cache_file), "Cache file was not created"

    # Now, create a new dataset instance and check that it loads from the cache
    # We can verify this by checking that the tiler is not called again
    with patch.object(Tiler, 'tile', side_effect=AssertionError("Tiler should not be called")) as mock_tile:
        dataset2 = WSIDataset(dummy_data, cache_dir=cache_dir)
        _ = dataset2[0]

    # Clean up the cache
    os.remove(cache_file)
    os.rmdir(cache_dir)
