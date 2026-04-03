"""
TV-of-normal inpainting script — runs inside Docker with FEniCS.

Mirrors the repo's inpainting pipeline:
  - add_orientation_and_indicator.py  (orient + indicator)
  - Newton/test.py  (AugmentedLagrangian + ADMM)

The mesh (remeshed.xml + physical_region.xml) is pre-built by the host-side
bridge (tv_normal_bridge package). All FEniCS operations are imported from
the upstream repo.

Paper: Baumgaertner et al., arXiv:2012.11748v2, Section 6.
"""

import argparse
import os
import sys
import numpy as np


def _setup_repo_imports(repo_dir):
    """Add the upstream repo to sys.path so its modules can be imported.

    Also patches 'import ufl' -> 'import ufl_legacy as ufl' at the module
    level. The upstream repo was written for old FEniCS where ufl and dolfin
    shared the same UFL version. The scientificcomputing/fenics image ships
    both ufl (2022.x) and ufl_legacy — dolfin uses ufl_legacy internally,
    so the repo code must use ufl_legacy too.
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path[:] = [p for p in sys.path if os.path.abspath(p) != script_dir]
    sys.path.insert(0, repo_dir)

    # Make 'import ufl' and 'from ufl import ...' resolve to ufl_legacy, for
    # compatibility resolution
    import ufl_legacy
    sys.modules['ufl'] = ufl_legacy


def step_a_orient_and_indicator(work_dir):
    """Step A: Orient mesh + create indicator — mirrors add_orientation_and_indicator.py."""
    import dolfin as df
    import utils.utils

    xml_path = os.path.join(work_dir, 'remeshed.xml')
    phys_path = os.path.join(work_dir, 'remeshed_physical_region.xml')
    h5_path = os.path.join(work_dir, 'remeshed.h5')

    mesh = df.Mesh(xml_path)
    mesh.init()

    subdomain = df.MeshFunction("size_t", mesh, phys_path)

    utils.utils.Orientate(mesh)

    CG = df.FunctionSpace(mesh, "CG", 1)
    f = df.Function(CG)
    fvec = np.ones(f.vector().get_local().size)
    dofmap = CG.dofmap()

    print(f'    Mesh: {subdomain.size()} cells, {mesh.num_vertices()} vertices, '
          f'{mesh.num_cells()} cells')

    for c in df.cells(mesh):
        for v in c.entities(0):
            if subdomain[c.index()] == 0:
                dof = dofmap.entity_dofs(mesh, 0, [v])[0]
                fvec[dof] = 0.0
    f.vector().set_local(fvec)

    file = utils.utils.SaveMeshH5(mesh, h5_path, closeFile=False)
    file.write(f, "vertices")
    file.close()

    print(f'    Oriented and saved: {h5_path}')
    return h5_path


def step_b_run_optimization(work_dir, beta, tau, rho, max_outer_iter, max_inner_iter):
    """Step B: Run TV inpainting — mirrors FandiskInpainting/Newton/test.py."""
    import dolfin as df
    import utils.utils
    from AugmentedLagrangian import AugmentedLagrangian
    from smooth_update import Newton
    from ADMM import ADMM

    h5_path = os.path.join(work_dir, 'remeshed.h5')
    output_xdmf = os.path.join(work_dir, 'output')
    os.makedirs(output_xdmf, exist_ok=True)

    mesh, file = utils.utils.ReadMeshH5(h5_path, closeFile=False)
    mesh.init()

    CG_scalar = df.FunctionSpace(mesh, "CG", 1)
    moveable_vertices = df.Function(CG_scalar)
    file.read(moveable_vertices, "vertices")

    vec = moveable_vertices.vector().get_local()
    n_fixed_verts = int(np.sum(vec < 0.5))
    n_moveable_verts = int(np.sum(vec >= 0.5))
    print(f'    Mesh: {mesh.num_vertices()} vertices, {mesh.num_cells()} cells')
    print(f'    Indicator: {n_fixed_verts} fixed, {n_moveable_verts} moveable vertices')

    # Workaround for open-boundary meshes:
    # Use tracked_vertices (soft constraint) instead of DirichletBC
    # which fails on open manifold meshes.
    tracked_fn = df.Function(CG_scalar)
    tracked_fn.vector().set_local(1.0 - vec)

    AL = AugmentedLagrangian(
        mesh,
        rho=rho,
        beta=beta,
        tau=tau,
        tracked_vertices=tracked_fn,
        fixed_vertices=None
    )

    fout = df.XDMFFile(df.MPI.comm_world, os.path.join(output_xdmf, 'Classic.xdmf'))
    fout.parameters["flush_output"] = True
    fout.parameters["rewrite_function_mesh"] = True

    def cb(AL, i):
        fout.write(AL.movefun, float(i))

    # Monkey-patch shape_residual: df.solve() with dS forms can fail on open
    # manifold meshes. shape_residual is only used for logging, not optimization.
    _original_shape_residual = AL.shape_residual
    def _safe_shape_residual():
        try:
            return _original_shape_residual()
        except RuntimeError:
            return 0.0
    AL.shape_residual = _safe_shape_residual

    print(f'    Running ADMM: beta={beta}, tau={tau}, rho={rho}, '
          f'outer={max_outer_iter}, inner={max_inner_iter}')

    ADMM(AL, Newton, cb=cb, max_outer_iter=max_outer_iter, max_inner_iter=max_inner_iter)

    print('    ADMM finished.')
    return mesh


def step_c_extract_normals(mesh, output_path):
    """Extract face normals from the deformed mesh and save to file."""
    import dolfin as df

    n = df.CellNormal(mesh)
    vectorDG = df.VectorFunctionSpace(mesh, "DG", 0)
    normal_fun = df.project(n, vectorDG)

    coords = mesh.coordinates()
    cells = mesh.cells()

    n_faces = mesh.num_cells()
    normals = np.zeros((n_faces, 3))
    dofmap0 = vectorDG.sub(0).dofmap()
    dofmap1 = vectorDG.sub(1).dofmap()
    dofmap2 = vectorDG.sub(2).dofmap()
    vec = normal_fun.vector().get_local()

    for c in df.cells(mesh):
        i = c.index()
        d0 = dofmap0.cell_dofs(i)[0]
        d1 = dofmap1.cell_dofs(i)[0]
        d2 = dofmap2.cell_dofs(i)[0]
        normals[i, 0] = vec[d0]
        normals[i, 1] = vec[d1]
        normals[i, 2] = vec[d2]

    np.save(output_path, {'vertices': coords, 'faces': cells, 'normals': normals})
    print(f'    Saved {n_faces} face normals to {output_path}')


def main():
    parser = argparse.ArgumentParser(
        description='TV-of-normal inpainting (runs inside Docker with FEniCS)')
    parser.add_argument('--work-dir', type=str, required=True,
                        help='Directory containing remeshed.xml and physical_region.xml')
    parser.add_argument('--output', type=str, required=True,
                        help='Output file path')
    parser.add_argument('--repo-dir', type=str,
                        default='/home/fenics/shared/tv-of-normal-newton-code',
                        help='Path to tv-of-normal-newton-code repo '
                             '(default: /home/fenics/shared/tv-of-normal-newton-code)')
    parser.add_argument('--beta', type=float, default=0.02,
                        help='TV regularization weight (default: 0.02)')
    parser.add_argument('--tau', type=float, default=1e-8,
                        help='Mesh quality barrier (default: 1e-8)')
    parser.add_argument('--rho', type=float, default=0.01,
                        help='Initial penalty parameter (default: 0.01)')
    parser.add_argument('--outer-iter', type=int, default=500,
                        help='ADMM outer iterations (default: 500)')
    parser.add_argument('--inner-iter', type=int, default=3,
                        help='Newton inner iterations per ADMM step (default: 3)')
    args = parser.parse_args()

    # Set up imports from the upstream repo
    _setup_repo_imports(args.repo_dir)

    import dolfin as df
    df.set_log_level(30)

    print('TV-of-Normal Inpainting (FEniCS)')
    print(f'  Work dir: {args.work_dir}')
    print(f'  Repo dir: {args.repo_dir}')
    print(f'  Parameters: beta={args.beta}, tau={args.tau}, rho={args.rho}')
    print(f'  Iterations: outer={args.outer_iter}, inner={args.inner_iter}')

    print('\nStep A: Orienting mesh and creating indicator...')
    step_a_orient_and_indicator(args.work_dir)

    print('\nStep B: Running TV optimization...')
    mesh = step_b_run_optimization(
        args.work_dir,
        beta=args.beta,
        tau=args.tau,
        rho=args.rho,
        max_outer_iter=args.outer_iter,
        max_inner_iter=args.inner_iter
    )

    print('\nStep C: Extracting normals...')
    step_c_extract_normals(mesh, args.output)

    print('\nDone.')


if __name__ == '__main__':
    main()
