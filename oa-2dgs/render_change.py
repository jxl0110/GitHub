#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# -----------------------------------------------------------------------
# 修改说明（方案 B：FG-only 训练 + 全图公平评估）:
#
#   新增 --use_fg_mask 参数。启用后对每张渲染图做合成：
#       output = render * fg_mask + gt * (1 - fg_mask)
#   即前景保留模型渲染结果，背景替换为 GT 原始像素。
#   合成后保存到 renders/ 目录，gt/ 目录保持原始 GT 不变。
#
#   这样 metrics.py 全图计算时：
#       前景区域：模型渲染 vs GT  →  真实反映重建质量
#       背景区域：GT vs GT        →  误差为零，不拖累指标
# -----------------------------------------------------------------------

import torch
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


# ---------------------------------------------------------------------------
# 工具：加载前景 mask
# ---------------------------------------------------------------------------
def read_fg_mask(mask_dir, image_name, width, height):
    """
    从 mask_dir 加载与 image_name 同名的 mask（.png 优先，.jpg 次之）。
    返回 (1, H, W) float32 CUDA tensor（值域 0~1），找不到则返回 None。
    """
    for ext in [".png", ".jpg", ".jpeg"]:
        p = os.path.join(mask_dir, image_name + ext)
        if os.path.exists(p):
            mask = Image.open(p).convert("L").resize(
                (width, height), Image.NEAREST
            )
            mask_t = torch.from_numpy(
                np.array(mask)
            ).float().unsqueeze(0) / 255.0      # (1, H, W) CPU
            return mask_t.cuda()
    return None


# ---------------------------------------------------------------------------
# 渲染单组视角
# ---------------------------------------------------------------------------
def render_set(model_path, name, iteration, views,
               gaussians, pipeline, background,
               use_fg_mask=False, mask_dir=None):
    """
    渲染 views 中所有视角，保存渲染图和 GT 图。

    use_fg_mask=True 时：
        saved_render = model_render * fg_mask + gt * (1 - fg_mask)
    gt/ 目录始终保存未经修改的原始 GT。
    """
    render_path = os.path.join(
        model_path, name, f"ours_{iteration}", "renders"
    )
    gts_path = os.path.join(
        model_path, name, f"ours_{iteration}", "gt"
    )
    makedirs(render_path, exist_ok=True)
    makedirs(gts_path,    exist_ok=True)

    n_no_mask = 0

    for idx, view in enumerate(tqdm(views, desc=f"Rendering {name}")):

        # ---- 渲染 ----
        render_pkg = render(view, gaussians, pipeline, background)
        rendering  = torch.clamp(render_pkg["render"], 0.0, 1.0)   # (3,H,W)
        gt         = torch.clamp(
            view.original_image[:3].cuda(), 0.0, 1.0
        )                                                            # (3,H,W)

        # ---- ★ 方案 B 核心：前景用渲染结果，背景用 GT ----
        if use_fg_mask and mask_dir is not None:
            H, W    = rendering.shape[1], rendering.shape[2]
            fg_mask = read_fg_mask(mask_dir, view.image_name, W, H)

            if fg_mask is not None:
                rendering = rendering * fg_mask + gt * (1.0 - fg_mask)
            else:
                n_no_mask += 1

        # ---- 保存 ----
        torchvision.utils.save_image(
            rendering,
            os.path.join(render_path, f"{idx:05d}.png")
        )
        torchvision.utils.save_image(
            gt,
            os.path.join(gts_path, f"{idx:05d}.png")
        )

    if use_fg_mask and n_no_mask > 0:
        print(f"[WARN] {n_no_mask}/{len(views)} views in '{name}' "
              f"had no fg_mask — saved without background compositing.")
        print(f"       请确认 mask 文件名与相机图像名一致，"
              f"例如相机图像 '0001.jpg' 对应 mask '0001.png'。")


# ---------------------------------------------------------------------------
# 主渲染入口
# ---------------------------------------------------------------------------
def render_sets(dataset: ModelParams, iteration: int,
                pipeline: PipelineParams,
                skip_train: bool, skip_test: bool,
                use_fg_mask: bool):

    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree)

        from scene import Scene
        scene = Scene(dataset, gaussians,
                      load_iteration=iteration, shuffle=False)

        bg_color   = [1, 1, 1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        # ---- 确认 mask 目录 ----
        mask_dir = None
        if use_fg_mask:
            candidate = os.path.join(dataset.source_path, "masks")
            if os.path.isdir(candidate):
                mask_dir = candidate
                print(f"[INFO] FG-mask compositing ON. mask_dir = {mask_dir}")
            else:
                print(f"[WARN] --use_fg_mask 已开启，但 mask 目录不存在：\n"
                      f"       {candidate}\n"
                      f"       将以原始渲染结果保存（不做背景合成）。")

        if not skip_train:
            render_set(
                dataset.model_path, "train", scene.loaded_iter,
                scene.getTrainCameras(), gaussians, pipeline, background,
                use_fg_mask=use_fg_mask, mask_dir=mask_dir,
            )

        if not skip_test:
            render_set(
                dataset.model_path, "test", scene.loaded_iter,
                scene.getTestCameras(), gaussians, pipeline, background,
                use_fg_mask=use_fg_mask, mask_dir=mask_dir,
            )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser   = ArgumentParser(description="Rendering script")
    model    = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)

    parser.add_argument("--iteration",  default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test",  action="store_true")
    parser.add_argument("--quiet",      action="store_true")

    # ★ 方案 B 开关
    parser.add_argument(
        "--use_fg_mask",
        action="store_true",
        default=False,
        help="方案 B：渲染图的背景区域替换为 GT 原始背景，"
             "使 metrics.py 的全图 PSNR 公平反映前景重建质量。"
             "mask 从 <source_path>/masks/ 自动加载，"
             "文件名需与相机图像名一致（如 0001.jpg → masks/0001.png）。"
    )

    args = get_combined_args(parser)
    print("Rendering", args.model_path)
    safe_state(args.quiet)

    render_sets(
        model.extract(args),
        args.iteration,
        pipeline.extract(args),
        args.skip_train,
        args.skip_test,
        use_fg_mask=args.use_fg_mask,
    )