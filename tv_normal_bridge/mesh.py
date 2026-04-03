"""Heightfield mesh creation and dolfin XML export."""

import os
import numpy as np


def _downsample_mask(mask, factor):
    """Downsample a boolean mask by factor, keeping True if any pixel is True."""
    H, W = mask.shape
    Hd = H // factor
    Wd = W // factor
    out = np.zeros((Hd, Wd), dtype=bool)
    for i in range(factor):
        for j in range(factor):
            out |= mask[i:Hd*factor:factor, j:Wd*factor:factor]
    return out


def _downsample_field(field, factor):
    """Downsample a field by averaging over factor x factor blocks."""
    H, W = field.shape
    Hd = H // factor
    Wd = W // factor
    return field[:Hd*factor, :Wd*factor].reshape(Hd, factor, Wd, factor).mean(axis=(1, 3))


def _write_dolfin_xml(path, vertices, triangles):
    """Write a dolfin XML mesh file (celltype=triangle, dim=3)."""
    with open(path, 'w') as f:
        f.write('<?xml version="1.0"?>\n')
        f.write('<dolfin xmlns:dolfin="https://fenicsproject.org/">\n')
        f.write(f'  <mesh celltype="triangle" dim="3">\n')
        f.write(f'    <vertices size="{len(vertices)}">\n')
        for i, v in enumerate(vertices):
            f.write(f'      <vertex index="{i}" x="{v[0]}" y="{v[1]}" z="{v[2]}"/>\n')
        f.write('    </vertices>\n')
        f.write(f'    <cells size="{len(triangles)}">\n')
        for i, tri in enumerate(triangles):
            f.write(f'      <triangle index="{i}" v0="{tri[0]}" v1="{tri[1]}" v2="{tri[2]}"/>\n')
        f.write('    </cells>\n')
        f.write('  </mesh>\n')
        f.write('</dolfin>\n')


def _write_dolfin_physical_region(path, region_values):
    """Write a dolfin XML mesh function (physical region marker per cell)."""
    with open(path, 'w') as f:
        f.write('<?xml version="1.0"?>\n')
        f.write('<dolfin xmlns:dolfin="https://fenicsproject.org/">\n')
        f.write(f'  <mesh_function type="uint" dim="2" size="{len(region_values)}">\n')
        for i, val in enumerate(region_values):
            f.write(f'    <entity index="{i}" value="{val}"/>\n')
        f.write('  </mesh_function>\n')
        f.write('</dolfin>\n')


def create_heightfield_mesh(depth, fg_mask, hole_mask, output_dir, downsample=1):
    """Create a triangle mesh from a height field and export as dolfin XML.

    Writes dolfin XML mesh + physical_region directly for FEniCS.
    Physical region: 0 = good (fixed), 1 = hole (moveable).

    Parameters
    ----------
    depth : (H, W) — depth values from normal integration.
    fg_mask : (H, W) bool — foreground mask.
    hole_mask : (H, W) bool — True for pixels to inpaint (subset of fg_mask).
    output_dir : str — directory to write mesh files and bridge data.
    downsample : int — downsample factor (1 = no downsampling).

    Returns
    -------
    bridge_data : dict with keys needed for mesh_normals_to_image.
    """
    os.makedirs(output_dir, exist_ok=True)

    if downsample > 1:
        depth = _downsample_field(depth, downsample)
        fg_mask = _downsample_mask(fg_mask, downsample)
        hole_mask = _downsample_mask(hole_mask, downsample)

    H, W = depth.shape

    # Build vertex grid: only foreground pixels become vertices
    vertex_index = np.full((H, W), -1, dtype=np.int32)
    fg_rows, fg_cols = np.where(fg_mask)
    n_verts = len(fg_rows)
    vertex_index[fg_rows, fg_cols] = np.arange(n_verts)

    # Vertex positions: x=col, y=(H-1-row) [y-up for MeshLab], z=depth
    vertices = np.zeros((n_verts, 3))
    vertices[:, 0] = fg_cols.astype(np.float64)
    vertices[:, 1] = (H - 1 - fg_rows).astype(np.float64)
    vertices[:, 2] = depth[fg_rows, fg_cols]

    # Build triangles: for each 2x2 quad where all 4 corners are foreground,
    # create 2 triangles. Mark each triangle as "good" or "hole".
    good_tris = []
    hole_tris = []

    for r in range(H - 1):
        for c in range(W - 1):
            v00 = vertex_index[r, c]
            v01 = vertex_index[r, c + 1]
            v10 = vertex_index[r + 1, c]
            v11 = vertex_index[r + 1, c + 1]

            if v00 < 0 or v01 < 0 or v10 < 0 or v11 < 0:
                continue

            any_hole = (hole_mask[r, c] or hole_mask[r, c + 1] or
                        hole_mask[r + 1, c] or hole_mask[r + 1, c + 1])

            # Winding for +z normals with y-up convention
            t1 = (v00, v10, v01)
            t2 = (v10, v11, v01)

            if any_hole:
                hole_tris.append(t1)
                hole_tris.append(t2)
            else:
                good_tris.append(t1)
                good_tris.append(t2)

    good_tris = np.array(good_tris, dtype=np.int32) if good_tris else np.zeros((0, 3), dtype=np.int32)
    hole_tris = np.array(hole_tris, dtype=np.int32) if hole_tris else np.zeros((0, 3), dtype=np.int32)

    print(f'    Mesh: {n_verts} vertices, {len(good_tris)} good triangles, '
          f'{len(hole_tris)} hole triangles')

    # Write dolfin XML mesh + physical_region for FEniCS
    all_tris = np.concatenate([good_tris, hole_tris], axis=0)
    phys_region = np.zeros(len(all_tris), dtype=np.int64)
    phys_region[len(good_tris):] = 1
    _write_dolfin_xml(os.path.join(output_dir, 'remeshed.xml'), vertices, all_tris)
    _write_dolfin_physical_region(
        os.path.join(output_dir, 'remeshed_physical_region.xml'), phys_region)

    # Save bridge data for converting mesh normals back to image space
    bridge_data = {
        'vertices': vertices,
        'vertex_rows': fg_rows,
        'vertex_cols': fg_cols,
        'vertex_index': vertex_index,
        'good_tris': good_tris,
        'hole_tris': hole_tris,
        'H': H, 'W': W,
        'downsample': downsample,
        'orig_H': H * downsample if downsample > 1 else H,
        'orig_W': W * downsample if downsample > 1 else W,
    }
    np.save(os.path.join(output_dir, 'bridge_data.npy'), bridge_data)

    return bridge_data
