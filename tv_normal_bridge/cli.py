"""Command-line interface for tv_normal_bridge."""

import argparse
import os
import subprocess
import sys


def cmd_prep(args):
    """Prepare mesh from surface normals."""
    from . import load_normals, load_mask, normals_to_depth, create_heightfield_mesh

    print(f'Loading normals from {args.normals} ...')
    normals, fg_mask = load_normals(args.normals)

    if args.fg_mask:
        fg_mask = load_mask(args.fg_mask)

    if args.hole_mask:
        hole_mask = load_mask(args.hole_mask)
    else:
        print('  No hole mask provided — using empty mask (denoising mode)')
        hole_mask = False * fg_mask

    H, W = normals.shape[:2]
    print(f'  Image size: {H} x {W}')
    print(f'  Foreground pixels: {fg_mask.sum()}')
    print(f'  Hole pixels: {hole_mask.sum()}')

    print('Integrating normals to depth ...')
    depth = normals_to_depth(normals, fg_mask)

    print(f'Creating heightfield mesh (downsample={args.downsample}) ...')
    create_heightfield_mesh(depth, fg_mask, hole_mask, args.output_dir,
                            downsample=args.downsample)

    print(f'Done. Work directory: {args.output_dir}')


def cmd_fenics(args):
    """Run FEniCS optimization via Docker."""
    work_dir = os.path.realpath(args.work_dir)
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(pkg_dir)

    cmd = [
        'docker', 'run', '--rm',
        '-v', f'{repo_root}:/home/fenics/shared:ro',
        '-v', f'{work_dir}:/home/fenics/work',
        args.docker_image,
        'python3', '/home/fenics/shared/docker/tv_inpaint_fenics.py',
        '--work-dir', '/home/fenics/work',
        '--repo-dir', '/home/fenics/shared/tv-of-normal-newton-code',
        '--output', '/home/fenics/work/result.npy',
        '--beta', str(args.beta),
        '--tau', str(args.tau),
        '--rho', str(args.rho),
        '--outer-iter', str(args.outer_iter),
        '--inner-iter', str(args.inner_iter),
    ]

    print(f'Running FEniCS in Docker ({args.docker_image}) ...')
    print(f'  Work dir: {work_dir}')
    result = subprocess.run(cmd)
    sys.exit(result.returncode)


def cmd_postprocess(args):
    """Convert mesh normals back to image."""
    from . import mesh_normals_to_image, save_normals

    print('Converting mesh normals to image ...')
    normals = mesh_normals_to_image(args.result, args.bridge)

    print(f'Saving to {args.output} ...')
    save_normals(args.output, normals)
    print('Done.')


def cmd_run(args):
    """Full pipeline: prep + fenics + postprocess."""
    from . import (load_normals, load_mask, normals_to_depth,
                   create_heightfield_mesh, mesh_normals_to_image, save_normals)

    work_dir = args.work_dir or os.path.join(os.path.dirname(args.output), '_tv_normal_work')
    os.makedirs(work_dir, exist_ok=True)

    # Prep
    print(f'Loading normals from {args.normals} ...')
    normals, fg_mask = load_normals(args.normals)

    if args.fg_mask:
        fg_mask = load_mask(args.fg_mask)

    if args.hole_mask:
        hole_mask = load_mask(args.hole_mask)
    else:
        hole_mask = False * fg_mask

    depth = normals_to_depth(normals, fg_mask)
    create_heightfield_mesh(depth, fg_mask, hole_mask, work_dir,
                            downsample=args.downsample)

    # FEniCS
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(pkg_dir)
    work_abs = os.path.realpath(work_dir)

    cmd = [
        'docker', 'run', '--rm',
        '-v', f'{repo_root}:/home/fenics/shared:ro',
        '-v', f'{work_abs}:/home/fenics/work',
        args.docker_image,
        'python3', '/home/fenics/shared/docker/tv_inpaint_fenics.py',
        '--work-dir', '/home/fenics/work',
        '--repo-dir', '/home/fenics/shared/tv-of-normal-newton-code',
        '--output', '/home/fenics/work/result.npy',
        '--beta', str(args.beta),
        '--tau', str(args.tau),
        '--rho', str(args.rho),
        '--outer-iter', str(args.outer_iter),
        '--inner-iter', str(args.inner_iter),
    ]

    print(f'\nRunning FEniCS in Docker ({args.docker_image}) ...')
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print('FEniCS optimization failed.', file=sys.stderr)
        sys.exit(result.returncode)

    # Postprocess
    result_path = os.path.join(work_dir, 'result.npy')
    bridge_path = os.path.join(work_dir, 'bridge_data.npy')

    print('\nConverting mesh normals to image ...')
    normals_out = mesh_normals_to_image(result_path, bridge_path)

    print(f'Saving to {args.output} ...')
    save_normals(args.output, normals_out)
    print('Done.')


def _add_fenics_params(parser):
    """Add shared FEniCS optimization parameters to a parser."""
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
    parser.add_argument('--docker-image', type=str, default='tv-normal-fenics',
                        help='Docker image name (default: tv-normal-fenics)')


def main():
    parser = argparse.ArgumentParser(
        prog='tv-normal-bridge',
        description='TV-of-Normal Bridge: surface normal map inpainting/denoising')
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # prep
    p_prep = subparsers.add_parser('prep',
        help='Prepare mesh from surface normals')
    p_prep.add_argument('--normals', type=str, required=True,
                        help='Input normal map image (.png, .tiff)')
    p_prep.add_argument('--fg-mask', type=str, default=None,
                        help='Foreground mask (optional, auto-detected from normals)')
    p_prep.add_argument('--hole-mask', type=str, default=None,
                        help='Hole mask for inpainting (.png)')
    p_prep.add_argument('--output-dir', type=str, default='./work',
                        help='Output work directory (default: ./work)')
    p_prep.add_argument('--downsample', type=int, default=1,
                        help='Downsample factor (default: 1)')

    # Docker FEniCS
    p_fenics = subparsers.add_parser('fenics',
        help='Run FEniCS optimization via Docker')
    p_fenics.add_argument('--work-dir', type=str, required=True,
                          help='Work directory from prep step')
    _add_fenics_params(p_fenics)

    # Postprocess
    p_post = subparsers.add_parser('postprocess',
        help='Convert mesh normals back to normal map image')
    p_post.add_argument('--result', type=str, required=True,
                        help='Path to FEniCS result file in work dir')
    p_post.add_argument('--bridge', type=str, required=True,
                        help='Path to bridge data file from prep')
    p_post.add_argument('--output', type=str, required=True,
                        help='Output normal map image (.png)')

    # run the full pipeline
    p_run = subparsers.add_parser('run',
        help='Full pipeline: prep + fenics + postprocess')
    p_run.add_argument('--normals', type=str, required=True,
                       help='Input normal map image (.png, .tiff)')
    p_run.add_argument('--fg-mask', type=str, default=None,
                       help='Foreground mask (optional)')
    p_run.add_argument('--hole-mask', type=str, default=None,
                       help='Hole mask for inpainting')
    p_run.add_argument('--output', type=str, required=True,
                       help='Output normal map image (.png)')
    p_run.add_argument('--work-dir', type=str, default=None,
                       help='Work directory (default: auto)')
    p_run.add_argument('--downsample', type=int, default=1,
                       help='Downsample factor (default: 1)')
    _add_fenics_params(p_run)

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    commands = {
        'prep': cmd_prep,
        'fenics': cmd_fenics,
        'postprocess': cmd_postprocess,
        'run': cmd_run,
    }
    commands[args.command](args)
