"""Convert optimized mesh normals back to an image-space normal map."""

import numpy as np


def mesh_normals_to_image(result_path, bridge_path):
    """Convert mesh face normals back to an image-space normal map.

    Parameters
    ----------
    result_path : str — path to FEniCS result file.
    bridge_path : str — path to bridge data file from create_heightfield_mesh.

    Returns
    -------
    normals : (H, W, 3) float64 — unit normal vectors (nx, ny, nz).
    """
    result = np.load(result_path, allow_pickle=True).item()
    bridge = np.load(bridge_path, allow_pickle=True).item()

    mesh_verts = result['vertices']    # (n_verts, 3)
    mesh_faces = result['faces']       # (n_faces, 3)
    face_normals = result['normals']   # (n_faces, 3)

    H = int(bridge['H'])
    W = int(bridge['W'])
    downsample = int(bridge['downsample'])
    orig_H = int(bridge['orig_H'])
    orig_W = int(bridge['orig_W'])
    vertex_rows = bridge['vertex_rows'].astype(int)
    vertex_cols = bridge['vertex_cols'].astype(int)

    # Accumulate face normals at vertices (average of incident faces)
    vertex_normals = np.zeros((len(mesh_verts), 3))
    vertex_counts = np.zeros(len(mesh_verts))
    for i, face in enumerate(mesh_faces):
        for vi in face:
            vertex_normals[vi] += face_normals[i]
            vertex_counts[vi] += 1
    nonzero = vertex_counts > 0
    vertex_normals[nonzero] /= vertex_counts[nonzero, np.newaxis]

    # Normalize
    norms = np.linalg.norm(vertex_normals, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    vertex_normals /= norms

    # Global sign check: flip if average nz < 0 so normals face camera (+z)
    mean_nz = np.mean(vertex_normals[nonzero, 2])
    if mean_nz < 0:
        vertex_normals = -vertex_normals

    # Map vertex normals to pixel grid
    nx_map = np.zeros((H, W))
    ny_map = np.zeros((H, W))
    nz_map = np.zeros((H, W))
    counts = np.zeros((H, W))

    n_original = len(vertex_rows)
    for i in range(n_original):
        r, c = vertex_rows[i], vertex_cols[i]
        nx_map[r, c] += vertex_normals[i, 0]
        ny_map[r, c] += vertex_normals[i, 1]
        nz_map[r, c] += vertex_normals[i, 2]
        counts[r, c] += 1

    valid = counts > 0
    nx_map[valid] /= counts[valid]
    ny_map[valid] /= counts[valid]
    nz_map[valid] /= counts[valid]

    # Normalize the averaged normals
    norm = np.sqrt(nx_map**2 + ny_map**2 + nz_map**2)
    norm = np.maximum(norm, 1e-12)
    nx_map /= norm
    ny_map /= norm
    nz_map /= norm

    normals = np.stack([nx_map, ny_map, nz_map], axis=-1)

    # Upsample if downsampled
    if downsample > 1:
        from scipy.ndimage import zoom
        normals = zoom(normals, (downsample, downsample, 1), order=1)[:orig_H, :orig_W, :]
        # Re-normalize after interpolation
        norm = np.linalg.norm(normals, axis=-1, keepdims=True)
        norm = np.maximum(norm, 1e-12)
        normals /= norm

    return normals
