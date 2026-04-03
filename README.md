# TV-of-Normal Bridge

Bridge between surface normal maps and the [TV-of-normal FEniCS optimizer](https://github.com/LukasBaumgaertner/tv-of-normal-newton-code) for mesh denoising and inpainting.

Based on: Baumgaertner et al., *"Mesh Denoising and Inpainting using the Total Variation of the Normal and a Shape Newton Approach"*
([	arXiv:2012.11748](https://arxiv.org/abs/2012.11748v2)).

Example data from: Deschaintre et al., *"Single-Image SVBRDF Capture with a Rendering-Aware Deep Network - Browser version"*
([arXiv:1810.09718](https://arxiv.org/abs/1810.09718)).

## Pipeline Overview

```
Surface normal map (PNG)
        |
  [1. prep]  integrate normals -> depth -> triangle mesh (dolfin XML)
        |
  [2. fenics]  TV-of-normal optimization via ADMM + Newton (Docker/FEniCS)
        |
  [3. postprocess]  map optimized mesh normals back to image
        |
Optimized normal map (PNG)
```

## Installation

```bash
git clone --recurse-submodules https://github.com/Ghaith-Chamaa/tv-of-normal-newton-surface-normal-map.git
cd tv-of-normal-newton-surface-normal-map
pip install -e .
```

If you already cloned without `--recurse-submodules`:

```bash
git submodule update --init
```

### Docker (for the FEniCS step)

```bash
docker build -t tv-normal-fenics docker/
```

## Quick Start

### CLI (full pipeline)

```bash
tv-normal-bridge run \
    --normals input_normals.png \
    --hole-mask hole_mask.png \
    --output result.png \
    --downsample 2
```

### CLI (step by step)

```bash
# 1. Prepare mesh from normal map
tv-normal-bridge prep \
    --normals input_normals.png \
    --hole-mask hole_mask.png \
    --output-dir ./work \
    --downsample 2

# 2. Run FEniCS optimization in Docker
tv-normal-bridge fenics \
    --work-dir ./work \
    --beta 0.02 --tau 1e-8

# 3. Convert result back to normal map
tv-normal-bridge postprocess \
    --result ./work/result.npy \
    --bridge ./work/bridge_data.npy \
    --output result.png
```

### Python API

```python
from tv_normal_bridge import (
    load_normals, normals_to_depth,
    create_heightfield_mesh, mesh_normals_to_image, save_normals
)

# Load normals from an RGB normal map image
normals, mask = load_normals('normals.png')

# Integrate to depth
depth = normals_to_depth(normals, mask)

# Create mesh for FEniCS
create_heightfield_mesh(depth, mask, hole_mask, './work', downsample=2)

# ... run FEniCS via Docker (see CLI or docker/run_fenics.sh) ...

# Convert result back to normal map image
normals_out = mesh_normals_to_image('./work/result.npy', './work/bridge_data.npy')
save_normals('result.png', normals_out)
```

## Input Format

**RGBMatBall convention** (camera/view space):
- R = X (right), G = Y (up), B = Z (toward viewer)
- Pixel values [0, 255] map to normal components [-1, 1]

Input and output are both PNG normal map images in this convention.

Masks can be loaded from PNG images (white = True).

## Optimization Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--beta` | 0.02 | TV regularization weight |
| `--tau` | 1e-8 | Mesh quality barrier |
| `--rho` | 0.01 | Initial ADMM penalty parameter |
| `--outer-iter` | 500 | ADMM outer iterations |
| `--inner-iter` | 3 | Newton iterations per ADMM step |

Defaults are from the paper (Section 6, Figure 6.2).

## Project Structure

```
tv_normal_bridge/       Host-side Python package (no FEniCS needed)
docker/                 FEniCS Docker image + inpainting script
tv-of-normal-newton-code/   Upstream repo (git submodule)
examples/               PNG examples
```

## Results

All examples use `--downsample 2` and default optimization parameters (`--beta 0.02`, `--tau 1e-8`, `--rho 0.01`, `--outer-iter 500`, `--inner-iter 3`).

### Herringbone Brick Floor

| Input | Hole Mask | Result |
|:-----:|:---------:|:------:|
| ![input](examples/Herringbone_Brick_Floor_-_ProceduralXparticle_board.png) | ![mask](examples/Herringbone_Brick_Floor_-_ProceduralXparticle_board_hole_mask.png) | ![result](results/Herringbone_Brick_Floor_-_ProceduralXparticle_board_result.png) |

```bash
tv-normal-bridge run \
    --normals examples/Herringbone_Brick_Floor_-_ProceduralXparticle_board.png \
    --hole-mask examples/Herringbone_Brick_Floor_-_ProceduralXparticle_board_hole_mask.png \
    --output results/Herringbone_Brick_Floor_-_ProceduralXparticle_board_result.png \
    --downsample 2
```

### Pavement Tile

| Input | Hole Mask | Result |
|:-----:|:---------:|:------:|
| ![input](examples/Pavement_Tile_1Xconcrete_085.png) | ![mask](examples/Pavement_Tile_1Xconcrete_085_hole_mask.png) | ![result](results/Pavement_Tile_1Xconcrete_085_result.png) |

```bash
tv-normal-bridge run \
    --normals examples/Pavement_Tile_1Xconcrete_085.png \
    --hole-mask examples/Pavement_Tile_1Xconcrete_085_hole_mask.png \
    --output results/Pavement_Tile_1Xconcrete_085_result.png \
    --downsample 2
```

### Small Rocks / Stone Tiles

| Input | Hole Mask | Result |
|:-----:|:---------:|:------:|
| ![input](examples/Small_rocksXstoneTiles_MASTER.png) | ![mask](examples/Small_rocksXstoneTiles_MASTER_hole_mask.png) | ![result](results/Small_rocksXstoneTiles_MASTER_result.png) |

```bash
tv-normal-bridge run \
    --normals examples/Small_rocksXstoneTiles_MASTER.png \
    --hole-mask examples/Small_rocksXstoneTiles_MASTER_hole_mask.png \
    --output results/Small_rocksXstoneTiles_MASTER_result.png \
    --downsample 2
```

## License

BSD 3-Clause (see [LICENSE](LICENSE)).

Vendored Frankot-Chellappa algorithm: BSD 3-Clause, UChicago Argonne, LLC
(see [THIRD_PARTY_LICENSES.txt](THIRD_PARTY_LICENSES.txt)).

The upstream [tv-of-normal-newton-code](https://github.com/LukasBaumgaertner/tv-of-normal-newton-code)
is referenced as a git submodule and is not redistributed as part of this package.

## Citation

```bibtex
@article{Baumg_rtner_2025,
   title={Mesh Denoising and Inpainting Using the Total Variation of the Normal and a Shape Newton Approach},
   volume={47},
   ISSN={1095-7197},
   url={http://dx.doi.org/10.1137/24M1646121},
   DOI={10.1137/24m1646121},
   number={1},
   journal={SIAM Journal on Scientific Computing},
   publisher={Society for Industrial & Applied Mathematics (SIAM)},
   author={Baumgärtner, Lukas and Bergmann, Ronny and Herzog, Roland and Schmidt, Stephan and Vidal-Núñez, José and Weiß, Manuel},
   year={2025},
   month=jan,
   pages={A300–A324} }

@article{DADDB18,
    author = "Deschaintre, Valentin and Aittala, Miika and Durand, Fr\'edo and Drettakis, George and Bousseau, Adrien",
    title = "Single-Image SVBRDF Capture with a Rendering-Aware Deep Network",
    journal = "ACM Transactions on Graphics (SIGGRAPH Conference Proceedings)",
    number = "128",
    volume = "37",
    pages = "15",
    month = "aug",
    year = "2018",
    keywords = "material capture, appearance capture, SVBRDF, deep learning",
    url = "http://www-sop.inria.fr/reves/Basilic/2018/DADDB18" }

```
