"""
WSI attention visualization.
"""
import openslide
import numpy as np
import matplotlib.pyplot as plt
import json

def generate_wsi_attention_heatmap(
    slide_path,
    model,
    tile_coords,
    attention_scores,
    output_path="attention_heatmap.png",
    top_k=10,
):
    """
    Generates an attention heatmap on a WSI and exports the top tiles.
    """
    slide = openslide.OpenSlide(slide_path)

    # Create a blank image for the heatmap
    heatmap = np.zeros(slide.level_dimensions[0])

    # Populate the heatmap with attention scores
    for (x, y), score in zip(tile_coords, attention_scores):
        heatmap[y:y+256, x:x+256] = score # Assuming tile size of 256

    # Plot the heatmap
    plt.imshow(slide.read_region((0, 0), 0, slide.level_dimensions[0]).convert("RGB"))
    plt.imshow(heatmap, cmap='viridis', alpha=0.5)
    plt.savefig(output_path)
    print(f"Attention heatmap saved to {output_path}")

    # Export top tiles
    top_indices = np.argsort(attention_scores)[-top_k:]
    top_tiles_info = {
        "top_tiles": [
            {
                "coords": tile_coords[i],
                "score": float(attention_scores[i])
            }
            for i in top_indices
        ]
    }
    with open("top_tiles.json", "w") as f:
        json.dump(top_tiles_info, f, indent=4)
    print("Top tiles information saved to top_tiles.json")
