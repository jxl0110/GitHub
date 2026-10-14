#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
# -----------------------------------------------------------------------
# 修改说明（方案 B：FG-only 训练 + 全图公平评估）:
#
#   新增 --use_fg_mask 参数。启用后在 export_image 完成后，
#   对 renders/ 目录里的每张图做合成：
#       saved_render = render * fg_mask + gt * (1 - fg_mask)
#   即前景保留模型渲染，背景替换为 GT 原始像素。
#   gt/ 目录保持不变，metrics.py 直接全图计算即可得到公平 PSNR。
# -----------------------------------------------------------------------

import torch
from scene import Scene
import os
import numpy as np
from PIL import Image
from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render
import torchvision
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
from utils.mesh_utils import GaussianExtractor, to_cam_open3d, post_process_mesh
from utils.render_utils import generate_path, create_videos

import open3d as o3d

def attach_external_masks_to_cameras(cameras, mask_dir):
    """
    Attach masks from <source_path>/masks to cam.gt_alpha_mask so bounded TSDF
    fusion can suppress background depth even when source images are plain RGB.
    """
    n_loaded = 0
    for cam in cameras:
        mask_path = None
        for ext in [".png", ".jpg", ".jpeg"]:
            candidate = os.path.join(mask_dir, cam.image_name + ext)
            if os.path.exists(candidate):
                mask_path = candidate
                break

        if mask_path is None:
            cam.gt_alpha_mask = None
            continue

        mask = Image.open(mask_path).convert("L").resize(
            (cam.image_width, cam.image_height), Image.NEAREST
        )
        mask_t = torch.from_numpy(np.array(mask)).float() / 255.0
        cam.gt_alpha_mask = mask_t.unsqueeze(0)
        n_loaded += 1

    return n_loaded


# ---------------------------------------------------------------------------
# 新增工具函数：对已保存的 renders/ 目录做背景合成
# ---------------------------------------------------------------------------
def composite_renders_with_gt_background(render_dir, gt_dir, mask_dir, cameras):
    """
    对 render_dir 里的所有渲染图做 FG-mask 背景合成：
        output = render * fg_mask + gt * (1 - fg_mask)
    合成结果覆盖写回 render_dir，gt_dir 不变。

    Args:
        render_dir : renders/ 目录路径
        gt_dir     : gt/ 目录路径
        mask_dir   : masks/ 目录路径（mask 文件名需与相机 image_name 一致）
        cameras    : 相机列表（与 export_image 使用的顺序相同）
    """
    render_files = sorted(os.listdir(render_dir))
    gt_files     = sorted(os.listdir(gt_dir))
    n_no_mask    = 0

    for idx, (cam, r_fname, g_fname) in enumerate(
            tqdm(zip(cameras, render_files, gt_files),
                 total=len(cameras),
                 desc="  Compositing background")):

        render_img = np.array(
            Image.open(os.path.join(render_dir, r_fname)).convert("RGB"),
            dtype=np.float32) / 255.0
        gt_img = np.array(
            Image.open(os.path.join(gt_dir, g_fname)).convert("RGB"),
            dtype=np.float32) / 255.0

        H, W = render_img.shape[:2]

        fg_mask = None
        for ext in [".png", ".jpg", ".jpeg"]:
            p = os.path.join(mask_dir, cam.image_name + ext)
            if os.path.exists(p):
                mask = Image.open(p).convert("L").resize((W, H), Image.NEAREST)
                fg_mask = np.array(mask, dtype=np.float32)[..., None] / 255.0
                break

        if fg_mask is None:
            n_no_mask += 1
            continue

        composited = render_img * fg_mask + gt_img * (1.0 - fg_mask)
        composited = np.clip(composited * 255.0, 0, 255).astype(np.uint8)
        Image.fromarray(composited).save(os.path.join(render_dir, r_fname))

    if n_no_mask > 0:
        print(f"  [WARN] {n_no_mask}/{len(cameras)} views had no fg_mask "
              f"— those renders were NOT composited.")
        print(f"         请确认 masks/ 目录里的文件名与相机 image_name 一致，"
              f"例如 image_name='0001' 对应 masks/0001.png")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = ArgumentParser(description="Testing script parameters")
    model    = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration",   default=-1,   type=int)
    parser.add_argument("--skip_train",  action="store_true")
    parser.add_argument("--skip_test",   action="store_true")
    parser.add_argument("--skip_mesh",   action="store_true")
    parser.add_argument("--quiet",       action="store_true")
    parser.add_argument("--render_path", action="store_true")
    parser.add_argument("--voxel_size",  default=-1.0, type=float,
                        help='Mesh: voxel size for TSDF')
    parser.add_argument("--depth_trunc", default=-1.0, type=float,
                        help='Mesh: Max depth range for TSDF')
    parser.add_argument("--sdf_trunc",   default=-1.0, type=float,
                        help='Mesh: truncation value for TSDF')
    parser.add_argument("--num_cluster", default=50,   type=int,
                        help='Mesh: number of connected clusters to export')
    parser.add_argument("--unbounded",   action="store_true",
                        help='Mesh: using unbounded mode for meshing')
    parser.add_argument("--mesh_res",    default=1024, type=int,
                        help='Mesh: resolution for unbounded mesh extraction')

    # ★ 新增：方案 B 背景合成开关
    parser.add_argument(
        "--use_fg_mask",
        action="store_true",
        default=False,
        help="方案 B：export_image 完成后，将渲染图的背景区域替换为 GT 原始背景，"
             "使 metrics.py 的全图 PSNR 公平反映前景重建质量。"
             "mask 从 <source_path>/masks/ 自动加载，"
             "文件名需与相机 image_name 一致（如 image_name='0001' -> masks/0001.png）。"
    )

    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    dataset, iteration, pipe = (
        model.extract(args), args.iteration, pipeline.extract(args)
    )
    gaussians  = GaussianModel(dataset.sh_degree)
    scene      = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
    bg_color   = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    train_dir = os.path.join(args.model_path, 'train', "ours_{}".format(scene.loaded_iter))
    test_dir  = os.path.join(args.model_path, 'test',  "ours_{}".format(scene.loaded_iter))
    gaussExtractor = GaussianExtractor(gaussians, render, pipe, bg_color=bg_color)

    # ---- 确认 mask 目录 ----
    mask_dir = None
    if args.use_fg_mask:
        candidate = os.path.join(dataset.source_path, "masks")
        if os.path.isdir(candidate):
            mask_dir = candidate
            print(f"[INFO] FG-mask compositing ON. mask_dir = {mask_dir}")
        else:
            print(f"[WARN] --use_fg_mask 已开启，但 mask 目录不存在：\n"
                  f"       {candidate}\n"
                  f"       将跳过背景合成，保存原始渲染结果。")

    if mask_dir is not None:
        n_train_masks = attach_external_masks_to_cameras(
            scene.getTrainCameras(), mask_dir
        )
        n_test_masks = attach_external_masks_to_cameras(
            scene.getTestCameras(), mask_dir
        )
        print(
            f"[INFO] External masks attached for TSDF fusion: "
            f"{n_train_masks}/{len(scene.getTrainCameras())} train, "
            f"{n_test_masks}/{len(scene.getTestCameras())} test"
        )

    # =========================================================
    # 训练集
    # =========================================================
    if not args.skip_train:
        print("export training images ...")
        os.makedirs(train_dir, exist_ok=True)
        train_cameras = scene.getTrainCameras()
        gaussExtractor.reconstruction(train_cameras)
        gaussExtractor.export_image(train_dir)

        # ★ 方案 B：export 完成后做背景合成
        if args.use_fg_mask and mask_dir is not None:
            print("compositing training renders with GT background ...")
            composite_renders_with_gt_background(
                render_dir=os.path.join(train_dir, "renders"),
                gt_dir=os.path.join(train_dir, "gt"),
                mask_dir=mask_dir,
                cameras=train_cameras,
            )

    # =========================================================
    # 测试集
    # =========================================================
    if (not args.skip_test) and (len(scene.getTestCameras()) > 0):
        print("export rendered testing images ...")
        os.makedirs(test_dir, exist_ok=True)
        test_cameras = scene.getTestCameras()
        gaussExtractor.reconstruction(test_cameras)
        gaussExtractor.export_image(test_dir)

        # ★ 方案 B：export 完成后做背景合成
        if args.use_fg_mask and mask_dir is not None:
            print("compositing test renders with GT background ...")
            composite_renders_with_gt_background(
                render_dir=os.path.join(test_dir, "renders"),
                gt_dir=os.path.join(test_dir, "gt"),
                mask_dir=mask_dir,
                cameras=test_cameras,
            )

    # =========================================================
    # 轨迹渲染视频（无对应 GT，不做背景合成）
    # =========================================================
    if args.render_path:
        print("render videos ...")
        traj_dir = os.path.join(args.model_path, 'traj', "ours_{}".format(scene.loaded_iter))
        os.makedirs(traj_dir, exist_ok=True)
        n_fames  = 240
        cam_traj = generate_path(scene.getTrainCameras(), n_frames=n_fames)
        gaussExtractor.reconstruction(cam_traj)
        gaussExtractor.export_image(traj_dir)
        create_videos(base_dir=traj_dir,
                      input_dir=traj_dir,
                      out_name='render_traj',
                      num_frames=n_fames)

    # =========================================================
    # Mesh 导出（不受 use_fg_mask 影响）
    # =========================================================
    if not args.skip_mesh:
        print("export mesh ...")
        os.makedirs(train_dir, exist_ok=True)
        gaussExtractor.gaussians.active_sh_degree = 0
        gaussExtractor.reconstruction(scene.getTrainCameras())

        if args.unbounded:
            name = 'fuse_unbounded.ply'
            mesh = gaussExtractor.extract_mesh_unbounded(resolution=args.mesh_res)
        else:
            name        = 'fuse.ply'
            depth_trunc = (gaussExtractor.radius * 2.0
                           if args.depth_trunc < 0 else args.depth_trunc)
            voxel_size  = (depth_trunc / args.mesh_res
                           if args.voxel_size < 0  else args.voxel_size)
            sdf_trunc   = (5.0 * voxel_size
                           if args.sdf_trunc < 0   else args.sdf_trunc)
            mesh = gaussExtractor.extract_mesh_bounded(
                voxel_size=voxel_size,
                sdf_trunc=sdf_trunc,
                depth_trunc=depth_trunc,
            )

        o3d.io.write_triangle_mesh(os.path.join(train_dir, name), mesh)
        print("mesh saved at {}".format(os.path.join(train_dir, name)))

        mesh_post = post_process_mesh(mesh, cluster_to_keep=args.num_cluster)
        o3d.io.write_triangle_mesh(
            os.path.join(train_dir, name.replace('.ply', '_post.ply')), mesh_post
        )
        print("mesh post processed saved at {}".format(
            os.path.join(train_dir, name.replace('.ply', '_post.ply'))
        ))
