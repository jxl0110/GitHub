#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# -----------------------------------------------------------------------
# Plant-aware 2DGS — FG-only training (消融实验版):
#   --use_mask      : 启用前景 mask 引导的 loss(消融:mask 模块)
#   --use_occlusion : 启用遮挡感知 densification(消融:occlusion 模块)
#
#   四种组合覆盖完整消融实验:
#     (1) 无 flag          → Baseline(vanilla 2DGS)
#     (2) --use_mask       → +Mask only
#     (3) --use_occlusion  → +Occlusion only
#     (4) 两者都有          → Full model
#
#   其他设计保持不变:
#   - Train/Test 相机都加载 fg_mask(若 --use_mask 开启)
#   - iter <  OCC_START: 标准 densify_and_prune
#   - iter >= OCC_START: 遮挡感知 densification(若 --use_occlusion 开启)
#   - PSNR/L1 在前景 mask 内计算(若 --use_mask 开启)
#
# ★ 本次新增:
#   1. Alpha/silhouette 监督(LAMBDA_ALPHA):约束渲染 alpha 匹配 fg_mask,
#      从根源上消除背景 floater
#   2. 训练结束时多视角共识背景 prune,得到只含前景的纯净点云
# -----------------------------------------------------------------------

import os
import math
import random
import torch
import torchvision
import numpy as np
from PIL import Image
from random import randint
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render, network_gui
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
import uuid
from tqdm import tqdm
from utils.image_utils import psnr, render_net_image
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams

from weighted_loss import masked_loss
from occlusion_aware import PlantVisibilityEstimator

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


# ---------------------------------------------------------------------------
# 超参数
# ---------------------------------------------------------------------------
OCC_START_ITER    = 7000
OCC_BOOST         = 1.5
OCC_NUM_SRC_VIEWS = 2
OCC_ANGLE_MIN_DEG = 20.0
OCC_ANGLE_MAX_DEG = 45.0
OCC_DEPTH_REL_THR = 0.05

# ★ Alpha/silhouette 监督权重
#   推荐起点:0.1
#   - 背景 floater 仍多 → 提到 0.15~0.2
#   - 叶片边缘变薄/出现"瘦身" → 降到 0.05
LAMBDA_ALPHA = 0.1

# ★ 训练结束时的多视角背景 prune 参数
FINAL_PRUNE_VOTE_RATIO       = 0.5   # fg 票数占比 > 该值才保留
FINAL_PRUNE_MIN_OBSERVATIONS = 3     # 至少被多少视角观察到才视为可判定
FINAL_PRUNE_FG_THRESHOLD     = 0.5   # 单视角内 mask 采样值 > 此阈值算前景

# ★ 训练结束时的低质量 prune 参数
FINAL_PRUNE_OPACITY_THRESH   = 0.05  # opacity 低于此值删除
FINAL_PRUNE_MAX_SCALE_RATIO  = 0.05  # 尺寸 > scene_extent * 该值的删除(去 floater)


# ---------------------------------------------------------------------------
# 工具函数:给一批相机加载 fg_mask
# ---------------------------------------------------------------------------
def load_masks_for_cameras(cameras, mask_dir):
    """
    遍历 cameras,尝试从 mask_dir 加载同名 .png/.jpg mask。
    mask 会被 resize 到相机分辨率并归一化到 [0,1],
    以 (1, H, W) float tensor 存储在 cam.fg_mask(CPU)。
    没有对应 mask 文件的相机设 fg_mask=None。
    返回成功加载的数量。
    """
    n = 0
    for cam in cameras:
        mask_path_png = os.path.join(mask_dir, cam.image_name + ".png")
        mask_path_jpg = os.path.join(mask_dir, cam.image_name + ".jpg")
        mask_path = (mask_path_png if os.path.exists(mask_path_png) else
                     mask_path_jpg  if os.path.exists(mask_path_jpg) else None)
        if mask_path is not None:
            mask = Image.open(mask_path).convert("L").resize(
                (cam.image_width, cam.image_height)
            )
            mask_t = torch.from_numpy(np.array(mask)).float() / 255.0
            cam.fg_mask = mask_t.unsqueeze(0)   # (1, H, W),CPU
            n += 1
        else:
            cam.fg_mask = None
    return n


# ---------------------------------------------------------------------------
# 源视角采样
# ---------------------------------------------------------------------------
def sample_source_cameras_for_plant(all_cameras, ref_cam, num=2):
    """选角度差在 [OCC_ANGLE_MIN, OCC_ANGLE_MAX] 且 mask 面积相近的邻居视角"""
    ref_R = torch.tensor(ref_cam.R, dtype=torch.float32)
    ref_fg_area = 1.0
    if getattr(ref_cam, "fg_mask", None) is not None:
        ref_fg_area = ref_cam.fg_mask.sum().item()
    ref_fg_area = max(ref_fg_area, 1.0)

    candidates = []
    for cam in all_cameras:
        if cam.uid == ref_cam.uid:
            continue
        cam_R = torch.tensor(cam.R, dtype=torch.float32)
        cos_a = ((torch.trace(ref_R @ cam_R.T) - 1.0) / 2.0).clamp(-1, 1)
        ang   = torch.acos(cos_a).item()
        if not (math.radians(OCC_ANGLE_MIN_DEG) < ang < math.radians(OCC_ANGLE_MAX_DEG)):
            continue
        if getattr(cam, "fg_mask", None) is not None:
            area_ratio = cam.fg_mask.sum().item() / ref_fg_area
            if not (0.5 < area_ratio < 2.0):
                continue
        candidates.append((cam, ang))

    candidates.sort(key=lambda x: x[1])
    selected = [c for c, _ in candidates[:num]]

    if len(selected) < num:
        selected_uids = {c.uid for c in selected}
        pool = [c for c in all_cameras
                if c.uid != ref_cam.uid and c.uid not in selected_uids]
        if pool:
            extra = random.sample(pool, min(num - len(selected), len(pool)))
            selected += extra
    return selected


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------
def training(dataset, opt, pipe, testing_iterations, saving_iterations,
             checkpoint_iterations, checkpoint,
             use_mask: bool = False,        # 消融开关:mask 模块
             use_occlusion: bool = False):  # 消融开关:occlusion 模块

    # 在训练开始时打印当前消融配置,方便日志追踪
    print("=" * 60)
    print(f"[Ablation] use_mask      = {use_mask}")
    print(f"[Ablation] use_occlusion = {use_occlusion}")
    if not use_mask and not use_occlusion:
        print("[Ablation] Mode: Baseline(vanilla 2DGS)")
    elif use_mask and not use_occlusion:
        print("[Ablation] Mode: +Mask only")
    elif not use_mask and use_occlusion:
        print("[Ablation] Mode: +Occlusion only")
    else:
        print("[Ablation] Mode: Full model(+Mask +Occlusion)")
    print(f"[Ablation] LAMBDA_ALPHA   = {LAMBDA_ALPHA}")
    print("=" * 60)

    first_iter = 0
    tb_writer  = prepare_output_and_logger(dataset)

    gaussians = GaussianModel(dataset.sh_degree)
    scene     = Scene(dataset, gaussians)

    all_train_cameras = scene.getTrainCameras()
    all_test_cameras  = scene.getTestCameras()

    # 只有在 --use_mask 时才加载 fg_mask
    if use_mask:
        mask_dir = os.path.join(dataset.source_path, "masks")
        n_train = load_masks_for_cameras(all_train_cameras, mask_dir)
        n_test  = load_masks_for_cameras(all_test_cameras,  mask_dir)
        print(f"[INFO] fg_mask loaded: {n_train}/{len(all_train_cameras)} train "
              f"| {n_test}/{len(all_test_cameras)} test")
    else:
        # 未启用 mask,确保所有相机的 fg_mask 属性为 None
        for cam in all_train_cameras:
            cam.fg_mask = None
        for cam in all_test_cameras:
            cam.fg_mask = None
        print("[INFO] --use_mask 未启用 → 使用全图 loss(Baseline 模式)")

    # 遮挡检测器(--use_occlusion 开启后才实际使用)
    vis_estimator = PlantVisibilityEstimator(
        depth_rel_threshold=OCC_DEPTH_REL_THR,
        topk=2,
    )

    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color   = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end   = torch.cuda.Event(enable_timing=True)

    viewpoint_stack    = None
    ema_loss_for_log   = 0.0
    ema_dist_for_log   = 0.0
    ema_normal_for_log = 0.0
    ema_alpha_for_log  = 0.0   # ★ 新增

    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter  += 1

    for iteration in range(first_iter, opt.iterations + 1):
        iter_start.record()
        gaussians.update_learning_rate(iteration)

        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # -------- 选取训练视角 --------
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))

        # -------- 渲染 --------
        render_pkg = render(viewpoint_cam, gaussians, pipe, background)
        image                  = render_pkg["render"]            # (3,H,W)
        viewspace_point_tensor = render_pkg["viewspace_points"]
        visibility_filter      = render_pkg["visibility_filter"]
        radii                  = render_pkg["radii"]

        gt_image    = viewpoint_cam.original_image.cuda()        # (3,H,W)

        # 消融控制:--use_mask 未启用时 ref_fg 始终为 None
        fg_mask_cpu = getattr(viewpoint_cam, "fg_mask", None) if use_mask else None
        ref_fg      = fg_mask_cpu.cuda() if fg_mask_cpu is not None else None

        # ================================================================
        # Loss 计算
        #   --use_mask 启用 → FG-only loss(bg_weight=0.0)
        #   --use_mask 未启用 → 全图 loss(masked_loss 内部 fg_mask=None 退化为全图)
        # ================================================================
        loss, loss_dict = masked_loss(
            image, gt_image,
            fg_mask=ref_fg,          # None 时退化为全图 loss
            bg_weight=0.0,
            lambda_ssim=0.2,
        )
        Ll1_val = loss_dict["L_l1"]

        # ★ -----------------------------------------------------------
        # ★ Alpha/silhouette 监督
        # ★   让渲染 alpha 匹配前景 mask:
        # ★     - 前景区域 alpha → 1
        # ★     - 背景区域 alpha → 0
        # ★   这一项通过可微渲染把"背景应当透明"传回给所有投影到背景
        # ★   的 Gaussian,逼它们降 opacity 或被 split/prune 调整位置,
        # ★   是消除背景 floater 的根本方法。
        # ★   只在 use_mask 启用且 ref_fg 不为 None 时生效。
        # ★ -----------------------------------------------------------
        alpha_loss = torch.tensor(0.0, device=image.device)
        if ref_fg is not None and "rend_alpha" in render_pkg:
            rend_alpha = render_pkg["rend_alpha"]                # (1, H, W)
            alpha_loss = torch.abs(rend_alpha - ref_fg).mean()

        # 2DGS 正则项 —— 若有 mask 则只在前景内计算
        lambda_normal = opt.lambda_normal if iteration > 7000 else 0.0
        lambda_dist   = opt.lambda_dist   if iteration > 3000 else 0.0
        rend_dist   = render_pkg["rend_dist"]
        rend_normal = render_pkg["rend_normal"]
        surf_normal = render_pkg["surf_normal"]
        normal_error = (1.0 - (rend_normal * surf_normal).sum(dim=0))[None]

        if ref_fg is not None:
            normal_error = normal_error * ref_fg
            rend_dist    = rend_dist    * ref_fg

        normal_loss = lambda_normal * normal_error.mean()
        dist_loss   = lambda_dist   * rend_dist.mean()

        # ★ 把 alpha_loss 加进总 loss
        total_loss = loss + dist_loss + normal_loss + LAMBDA_ALPHA * alpha_loss
        total_loss.backward()
        iter_end.record()

        # -------- Logging --------
        with torch.no_grad():
            ema_loss_for_log   = 0.4 * loss.item()        + 0.6 * ema_loss_for_log
            ema_dist_for_log   = 0.4 * dist_loss.item()   + 0.6 * ema_dist_for_log
            ema_normal_for_log = 0.4 * normal_loss.item() + 0.6 * ema_normal_for_log
            ema_alpha_for_log  = 0.4 * alpha_loss.item()  + 0.6 * ema_alpha_for_log

            if iteration % 10 == 0:
                progress_bar.set_postfix({
                    "Loss":    f"{ema_loss_for_log:.5f}",
                    "distort": f"{ema_dist_for_log:.5f}",
                    "normal":  f"{ema_normal_for_log:.5f}",
                    "alpha":   f"{ema_alpha_for_log:.5f}",   # ★
                    "Points":  f"{len(gaussians.get_xyz)}",
                })
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # ★ 把 alpha_loss 也写到 tensorboard
            if tb_writer and iteration % 10 == 0:
                tb_writer.add_scalar(
                    "train_loss_patches/alpha_loss",
                    alpha_loss.item(), iteration,
                )

            training_report(
                tb_writer, iteration, Ll1_val, loss, l1_loss,
                iter_start.elapsed_time(iter_end),
                testing_iterations, scene, render, (pipe, background),
                use_mask=use_mask,   # 传入消融标志,控制评估方式
            )

            if iteration in saving_iterations:
                print(f"\n[ITER {iteration}] Saving Gaussians")
                scene.save(iteration)

            # ==================================================
            # Densification
            # ==================================================
            if iteration < opt.densify_until_iter:
                gaussians.max_radii2D[visibility_filter] = torch.max(
                    gaussians.max_radii2D[visibility_filter],
                    radii[visibility_filter],
                )
                gaussians.add_densification_stats(
                    viewspace_point_tensor, visibility_filter
                )

                if (iteration > opt.densify_from_iter and
                        iteration % opt.densification_interval == 0):
                    size_threshold = (20 if iteration > opt.opacity_reset_interval
                                      else None)

                    # 消融控制:
                    #   use_occlusion=True  且 iter>=OCC_START 且有 mask → 遮挡感知 densify
                    #   否则 → 标准 densify(含 Baseline、+Mask only、早期迭代)
                    use_occlusion_this_iter = (
                        use_occlusion and
                        iteration >= OCC_START_ITER and
                        ref_fg is not None      # occlusion 依赖 fg_mask 定位前景
                    )

                    if not use_occlusion_this_iter:
                        # 标准 densify(Baseline 或 +Mask only 模式,或早期迭代)
                        gaussians.densify_and_prune(
                            opt.densify_grad_threshold,
                            0.005,
                            scene.cameras_extent,
                            size_threshold,
                        )
                    else:
                        # 遮挡感知 densify(+Occlusion 或 Full model 模式)
                        src_cams = sample_source_cameras_for_plant(
                            all_train_cameras, viewpoint_cam, num=OCC_NUM_SRC_VIEWS
                        )
                        if len(src_cams) == 0:
                            # 找不到合适源视角时回退到标准 densify
                            gaussians.densify_and_prune(
                                opt.densify_grad_threshold, 0.005,
                                scene.cameras_extent, size_threshold,
                            )
                        else:
                            src_depths, src_masks = [], []
                            all_have_mask = True
                            for cam in src_cams:
                                pkg = render(cam, gaussians, pipe, background)
                                src_depths.append(pkg["surf_depth"])
                                m = getattr(cam, "fg_mask", None)
                                if m is None:
                                    all_have_mask = False
                                    src_masks.append(None)
                                else:
                                    src_masks.append(m.cuda())

                            vis_map = vis_estimator.compute_visibility_map(
                                ref_depth=render_pkg["surf_depth"].detach(),
                                ref_camera=viewpoint_cam,
                                src_depths=[d.detach() for d in src_depths],
                                src_cameras=src_cams,
                                ref_fg_mask=ref_fg,
                                src_fg_masks=src_masks if all_have_mask else None,
                            )

                            if iteration % 2000 == 0:
                                _save_debug_vis(
                                    iteration, gt_image, ref_fg, vis_map
                                )

                            gaussians.densify_and_prune_with_occlusion(
                                max_grad=opt.densify_grad_threshold,
                                visibility_map=vis_map,
                                fg_mask=ref_fg,
                                camera=viewpoint_cam,
                                scene_extent=scene.cameras_extent,
                                occlusion_boost=OCC_BOOST,
                                size_threshold=size_threshold,
                                min_opacity=0.005,
                            )

                if (iteration % opt.opacity_reset_interval == 0 or
                        (dataset.white_background and
                         iteration == opt.densify_from_iter)):
                    gaussians.reset_opacity()

            # -------- Optimizer step --------
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)

            if iteration in checkpoint_iterations:
                print(f"\n[ITER {iteration}] Saving Checkpoint")
                torch.save(
                    (gaussians.capture(), iteration),
                    scene.model_path + "/chkpnt" + str(iteration) + ".pth",
                )

        # -------- Network GUI --------
        with torch.no_grad():
            if network_gui.conn is None:
                network_gui.try_connect(dataset.render_items)
            while network_gui.conn is not None:
                try:
                    net_image_bytes = None
                    (custom_cam, do_training, keep_alive,
                     scaling_modifer, render_mode) = network_gui.receive()
                    if custom_cam is not None:
                        render_pkg_gui = render(
                            custom_cam, gaussians, pipe, background, scaling_modifer
                        )
                        net_image = render_net_image(
                            render_pkg_gui, dataset.render_items,
                            render_mode, custom_cam,
                        )
                        net_image_bytes = memoryview(
                            (torch.clamp(net_image, 0.0, 1.0) * 255)
                            .byte().permute(1, 2, 0).contiguous().cpu().numpy()
                        )
                    metrics_dict = {
                        "#": gaussians.get_opacity.shape[0],
                        "loss": ema_loss_for_log,
                    }
                    network_gui.send(net_image_bytes, dataset.source_path, metrics_dict)
                    if do_training and (iteration < int(opt.iterations) or
                                        not keep_alive):
                        break
                except Exception:
                    network_gui.conn = None

    # =====================================================================
    # ★ 训练结束后:多视角共识背景 prune + 低质量 prune
    # ★   只在 use_mask 启用时执行(需要 fg_mask 数据)
    # ★   清理后保存到 iteration = opt.iterations + 1,以免覆盖原始结果
    # =====================================================================
    if use_mask:
        print("\n" + "=" * 60)
        print("[INFO] 训练完成,执行最终多视角共识背景 prune ...")
        print("=" * 60)

        n_before = gaussians.get_xyz.shape[0]

        # Step 1: 多视角共识 prune,删除"绝大多数视角判为背景"的 Gaussian
        gaussians.prune_background_by_multiview_mask(
            cameras=all_train_cameras,
            fg_threshold=FINAL_PRUNE_FG_THRESHOLD,
            vote_ratio=FINAL_PRUNE_VOTE_RATIO,
            min_observations=FINAL_PRUNE_MIN_OBSERVATIONS,
        )

        # Step 2: 低质量 prune,删除剩余的低 opacity / 异常大 floater
        '''gaussians.prune_low_quality(
            opacity_thresh=FINAL_PRUNE_OPACITY_THRESH,
            max_scale_ratio=FINAL_PRUNE_MAX_SCALE_RATIO,
            scene_extent=scene.cameras_extent,
        )'''

        n_after = gaussians.get_xyz.shape[0]
        print(f"[INFO] 最终清理结果: {n_before} → {n_after} "
              f"(删除 {n_before - n_after} 个 Gaussian, "
              f"占比 {(n_before - n_after) / max(n_before, 1) * 100:.1f}%)")

        # 保存清理后的点云,用 iteration+1 作为后缀避免覆盖原始结果
        clean_iteration = opt.iterations + 1
        print(f"[INFO] 保存清理后的纯前景点云到 iteration={clean_iteration}")
        scene.save(clean_iteration)
    else:
        print("\n[INFO] --use_mask 未启用,跳过最终背景 prune")


# ---------------------------------------------------------------------------
# Debug 可视化
# ---------------------------------------------------------------------------
def _save_debug_vis(iteration, gt_image, fg_mask, visibility_map):
    os.makedirs("debug_vis", exist_ok=True)
    H, W = gt_image.shape[1:]
    vis_colored      = torch.zeros(3, H, W)
    vis_sq           = visibility_map.squeeze().cpu()
    vis_colored[0]   = 1.0 - vis_sq   # 红:遮挡
    vis_colored[1]   = vis_sq         # 绿:可见
    torchvision.utils.save_image(
        vis_colored, f"debug_vis/vis_{iteration:05d}.png")
    torchvision.utils.save_image(
        gt_image.cpu(), f"debug_vis/gt_{iteration:05d}.png")
    if fg_mask is not None:
        torchvision.utils.save_image(
            fg_mask.cpu(), f"debug_vis/fg_{iteration:05d}.png")


# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------
def prepare_output_and_logger(args):
    if not args.model_path:
        unique_str   = os.getenv("OAR_JOB_ID") or str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[:10])
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), "w") as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer


@torch.no_grad()
def training_report(tb_writer, iteration, Ll1_val, loss, l1_loss_fn,
                    elapsed, testing_iterations, scene, renderFunc, renderArgs,
                    use_mask: bool = False):  # 消融标志
    if tb_writer:
        tb_writer.add_scalar("train_loss_patches/reg_loss",   Ll1_val,     iteration)
        tb_writer.add_scalar("train_loss_patches/total_loss", loss.item(), iteration)
        tb_writer.add_scalar("iter_time",                     elapsed,     iteration)
        tb_writer.add_scalar("total_points",
                             scene.gaussians.get_xyz.shape[0], iteration)

    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = (
            {"name": "test",  "cameras": scene.getTestCameras()},
            {"name": "train", "cameras": [
                scene.getTrainCameras()[idx % len(scene.getTrainCameras())]
                for idx in range(5, 30, 5)
            ]},
        )

        for config in validation_configs:
            if not config["cameras"]:
                continue
            l1_test   = 0.0
            psnr_test = 0.0

            for idx, viewpoint in enumerate(config["cameras"]):
                render_pkg = renderFunc(viewpoint, scene.gaussians, *renderArgs)
                image    = torch.clamp(render_pkg["render"], 0.0, 1.0).cuda()
                gt_image = torch.clamp(viewpoint.original_image.cuda(), 0.0, 1.0)

                # 消融控制:--use_mask 未启用时使用全图评估
                fg_mask_cpu = getattr(viewpoint, "fg_mask", None) if use_mask else None
                ref_fg_eval = fg_mask_cpu.cuda() if fg_mask_cpu is not None else None

                if ref_fg_eval is not None:
                    # FG-masked 评估:背景置零后计算指标
                    image_eval    = image    * ref_fg_eval
                    gt_image_eval = gt_image * ref_fg_eval
                    eval_mode_str = "FG-masked"
                else:
                    # Baseline 模式:全图评估
                    image_eval    = image
                    gt_image_eval = gt_image
                    eval_mode_str = "Full-image"

                if tb_writer and idx < 5:
                    from utils.general_utils import colormap
                    depth = render_pkg["surf_depth"]
                    depth = depth / depth.max()
                    depth = colormap(depth.cpu().numpy()[0], cmap="turbo")
                    tb_writer.add_images(
                        config["name"] + f"_view_{viewpoint.image_name}/depth",
                        depth[None], global_step=iteration,
                    )
                    tb_writer.add_images(
                        config["name"] + f"_view_{viewpoint.image_name}/render",
                        image[None], global_step=iteration,
                    )
                    try:
                        rend_alpha  = render_pkg["rend_alpha"]
                        rend_normal = render_pkg["rend_normal"] * 0.5 + 0.5
                        surf_normal = render_pkg["surf_normal"] * 0.5 + 0.5
                        tb_writer.add_images(
                            config["name"] + f"_view_{viewpoint.image_name}/rend_normal",
                            rend_normal[None], global_step=iteration,
                        )
                        tb_writer.add_images(
                            config["name"] + f"_view_{viewpoint.image_name}/surf_normal",
                            surf_normal[None], global_step=iteration,
                        )
                        tb_writer.add_images(
                            config["name"] + f"_view_{viewpoint.image_name}/rend_alpha",
                            rend_alpha[None], global_step=iteration,
                        )
                        rend_dist = colormap(render_pkg["rend_dist"].cpu().numpy()[0])
                        tb_writer.add_images(
                            config["name"] + f"_view_{viewpoint.image_name}/rend_dist",
                            rend_dist[None], global_step=iteration,
                        )
                    except Exception:
                        pass

                    if iteration == testing_iterations[0]:
                        tb_writer.add_images(
                            config["name"] + f"_view_{viewpoint.image_name}/ground_truth",
                            gt_image[None], global_step=iteration,
                        )

                # PSNR/L1 根据消融模式在 FG-masked 或全图上计算
                l1_test   += l1_loss_fn(image_eval, gt_image_eval).mean().double()
                psnr_test += psnr(image_eval, gt_image_eval).mean().double()

            psnr_test /= len(config["cameras"])
            l1_test   /= len(config["cameras"])
            print(f"\n[ITER {iteration}] Evaluating {config['name']} "
                  f"[{eval_mode_str} PSNR]: L1 {l1_test:.6f}  PSNR {psnr_test:.4f}")
            if tb_writer:
                tb_writer.add_scalar(
                    config["name"] + "/loss_viewpoint - l1_loss", l1_test, iteration
                )
                tb_writer.add_scalar(
                    config["name"] + "/loss_viewpoint - psnr", psnr_test, iteration
                )

        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--ip",   type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6009)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--test_iterations",       nargs="+", type=int,
                        default=[7_000, 30_000])
    parser.add_argument("--save_iterations",       nargs="+", type=int,
                        default=[7_000, 30_000])
    parser.add_argument("--quiet",                 action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint",      type=str,  default=None)

    # 消融实验开关
    parser.add_argument(
        "--use_mask",
        action="store_true",
        default=False,
        help=(
            "启用前景 mask 引导的 FG-only loss。\n"
            "未设置 → Baseline 或 +Occlusion only(全图 loss)\n"
            "设置   → +Mask only 或 Full model"
        ),
    )
    parser.add_argument(
        "--use_occlusion",
        action="store_true",
        default=False,
        help=(
            "启用遮挡感知的 densification(iter >= OCC_START_ITER 后生效)。\n"
            "未设置 → Baseline 或 +Mask only(标准 densify)\n"
            "设置   → +Occlusion only 或 Full model\n"
            "注意:--use_occlusion 依赖 --use_mask 提供的 fg_mask 定位前景,\n"
            "      单独使用时 occlusion-aware densify 在无 mask 的迭代中自动回退到标准 densify。"
        ),
    )

    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)
    safe_state(args.quiet)
    network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    training(
        lp.extract(args), op.extract(args), pp.extract(args),
        args.test_iterations, args.save_iterations,
        args.checkpoint_iterations, args.start_checkpoint,
        use_mask=args.use_mask,           # 传入消融标志
        use_occlusion=args.use_occlusion, # 传入消融标志
    )
    print("\nTraining complete.")