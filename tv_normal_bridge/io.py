"""Load and save surface normal maps as RGB images (RGBMatBall convention)."""

import numpy as np


def load_normals(path):
    """Load surface normals from an RGB normal map image.

    RGBMatBall convention (camera/view space):
    R = X (right), G = Y (up), B = Z (toward viewer).
    Pixel values [0, 255] map to [-1, 1].

    Parameters
    ----------
    path : str
        Path to the normal map image (.png, .tiff, .jpg, .bmp).

    Returns
    -------
    normals : (H, W, 3) float64
        Unit normal vectors (nx, ny, nz).
    mask : (H, W) bool
        True where normals are valid (nz > 0, camera-facing).
    """
    from PIL import Image
    img = Image.open(path)

    # Handle alpha channel as mask
    has_alpha = img.mode in ('RGBA', 'LA', 'PA')
    if has_alpha:
        alpha = np.array(img.split()[-1])
        alpha_mask = alpha > 127
    else:
        alpha_mask = None

    img_rgb = img.convert('RGB')
    arr = np.array(img_rgb, dtype=np.float64)

    # RGBMatBall convention: [0, 255] -> [-1, 1]
    nx = (arr[..., 0] / 255.0) * 2.0 - 1.0
    ny = (arr[..., 1] / 255.0) * 2.0 - 1.0
    nz = (arr[..., 2] / 255.0) * 2.0 - 1.0

    # Normalize
    norm = np.sqrt(nx**2 + ny**2 + nz**2)
    norm = np.maximum(norm, 1e-12)
    nx, ny, nz = nx / norm, ny / norm, nz / norm

    normals = np.stack([nx, ny, nz], axis=-1)
    mask = nz > 0  # camera-facing surfaces

    if alpha_mask is not None:
        mask = mask & alpha_mask

    return normals, mask


def save_normals(path, normals, mask=None):
    """Save surface normals as an RGB normal map image.

    RGBMatBall convention: (nx, ny, nz) in [-1, 1] -> [0, 255] per channel.

    Parameters
    ----------
    path : str
        Output image path (.png, .tiff, .jpg, .bmp).
    normals : (H, W, 3) float64
        Unit normal vectors (nx, ny, nz).
    mask : (H, W) bool, optional
        If provided, saved as the alpha channel.
    """
    from PIL import Image

    nx, ny, nz = normals[..., 0], normals[..., 1], normals[..., 2]

    # [-1, 1] -> [0, 255]
    r = ((nx + 1.0) / 2.0 * 255.0).clip(0, 255).astype(np.uint8)
    g = ((ny + 1.0) / 2.0 * 255.0).clip(0, 255).astype(np.uint8)
    b = ((nz + 1.0) / 2.0 * 255.0).clip(0, 255).astype(np.uint8)

    if mask is not None:
        a = (mask.astype(np.uint8) * 255)
        rgba = np.stack([r, g, b, a], axis=-1)
        img = Image.fromarray(rgba, mode='RGBA')
    else:
        rgb = np.stack([r, g, b], axis=-1)
        img = Image.fromarray(rgb, mode='RGB')

    img.save(path)


def load_mask(path):
    """Load a binary mask from an image file.

    Parameters
    ----------
    path : str
        Path to mask image (.png, .tiff, .jpg, .bmp). White = True.

    Returns
    -------
    mask : (H, W) bool
    """
    from PIL import Image
    img = Image.open(path).convert('L')
    return np.array(img) > 127
