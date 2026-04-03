"""TV-of-Normal Bridge: surface normal map inpainting/denoising.

Bridge between RGB surface normal maps and the TV-of-normal FEniCS optimizer
(Baumgaertner et al., arXiv:2012.11748v2).
"""

from .io import load_normals, save_normals, load_mask
from .integration import normals_to_depth
from .mesh import create_heightfield_mesh
from .postprocess import mesh_normals_to_image

__version__ = "0.1.0"

__all__ = [
    'load_normals', 'save_normals', 'load_mask',
    'normals_to_depth',
    'create_heightfield_mesh',
    'mesh_normals_to_image',
]
