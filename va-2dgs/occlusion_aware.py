# -----------------------------------------------------------------------
# Plant-specific visibility estimator for 2DGS.
#
# 设计要点(针对植物/薄结构/密集自遮挡场景):
#   1. 只用 depth consistency,不用 color consistency
#      (叶片颜色高度同质,颜色 warping 信号不可靠)
#   2. 只在前景 mask 内计算,背景强制设 1
#   3. top-k mean 聚合,比 min 鲁棒
#   4. 源视角的 fg_mask 也参与 warping,避免"投到 src 背景里"被误判遮挡
#
# 注意: 本文件无需改动。可见性估计本身只在 fg_mask 内工作，
#       背景强制返回 1.0，与 FG-only 训练策略完全兼容。
# -----------------------------------------------------------------------
import torch
import torch.nn.functional as F
import numpy as np


class PlantVisibilityEstimator:
    """
    通过多视角深度一致性估计每个像素的可见性。
    visibility=1  → 多数源视角可见（自由空间）
    visibility<<1 → 被更近物体遮挡（真遮挡区域）

    Args:
        depth_rel_threshold: 相对深度误差阈值，默认 0.05 = 5%
        topk: 多源视角聚合时保留的最高 k 个分数
    """

    def __init__(self, depth_rel_threshold: float = 0.1, topk: int = 2):
        self.depth_rel_threshold = depth_rel_threshold
        self.topk = topk

    @torch.no_grad()
    def compute_visibility_map(
        self,
        ref_depth,          # (1, H, W)  来自 render_pkg["surf_depth"]
        ref_camera,
        src_depths,         # List[(1, H, W)]
        src_cameras,
        ref_fg_mask=None,   # (1, H, W) 前景=1
        src_fg_masks=None,  # List[(1, H, W)] or None
    ):
        H, W = ref_depth.shape[1:]
        device = ref_depth.device

        scores, valids = [], []
        for i, (src_depth, src_cam) in enumerate(zip(src_depths, src_cameras)):
            src_mask = src_fg_masks[i] if src_fg_masks is not None else None
            sampled_d, expected_d, sampled_m, valid = self._depth_warp(
                ref_depth, ref_camera, src_depth, src_cam, src_mask
            )
            if sampled_d is None:
                continue

            # 深度一致性：expected_d = ref 点在 src 相机 Z；sampled_d = src 深度图实测值
            rel_err = (expected_d - sampled_d).abs() / expected_d.clamp(min=1e-3)
            geom_consistent = (rel_err < self.depth_rel_threshold).float()

            # ref 点 warp 到 src 后落在背景区域 → 无信息，排除聚合
            if sampled_m is not None:
                valid = valid * (sampled_m > 0.5).float()

            scores.append(geom_consistent)
            valids.append(valid)

        if len(scores) == 0:
            return torch.ones(1, H, W, device=device)

        scores = torch.stack(scores, 0)   # (V, 1, H, W)
        valids = torch.stack(valids, 0)

        # top-k mean：只看每像素得分最高的 k 个视角
        scores_m = torch.where(valids > 0.5, scores, torch.full_like(scores, -1.0))
        k = min(self.topk, scores.shape[0])
        topk_vals, _ = scores_m.topk(k, dim=0)
        topk_vals = torch.clamp(topk_vals, min=0.0)
        cnt = (valids > 0.5).float().sum(0).clamp(max=k).clamp(min=1)
        vis_map = topk_vals.sum(0) / cnt

        # 无视角覆盖的像素 → 无信息，设为 1（不惩罚）
        no_cover = (valids.sum(0) < 0.5)
        vis_map = torch.where(no_cover, torch.ones_like(vis_map), vis_map)

        # ★ 背景强制设为 1：densification 的遮挡感知只在前景内生效
        if ref_fg_mask is not None:
            vis_map = torch.where(
                ref_fg_mask > 0.5, vis_map, torch.ones_like(vis_map)
            )

        # 轻微平滑去噪
        vis_map = F.avg_pool2d(
            vis_map.unsqueeze(0), 3, stride=1, padding=1
        ).squeeze(0)
        return vis_map.clamp(0.1, 1.0)

    # ------------------------------------------------------------------

    def _depth_warp(self, ref_depth, ref_cam, src_depth, src_cam, src_mask):
        """
        把 ref 每个像素通过自己的深度反投影 + 投到 src 相机，
        在 src 上采样 depth 和 mask，返回:
          sampled_src_depth : src 图上采到的深度
          expected_src_depth: ref 像素在 src 相机系的理论深度 Z
          sampled_src_mask  : src 图上采到的 mask（可选）
          valid_mask        : 像素是否在 src 图框内且 Z>0
        """
        device = ref_depth.device
        H, W = ref_depth.shape[1:]
        try:
            u = torch.arange(W, device=device).float()
            v = torch.arange(H, device=device).float()
            gv, gu = torch.meshgrid(v, u, indexing="ij")

            d = ref_depth.squeeze(0)
            fx_r, fy_r, cx_r, cy_r = self._intr(ref_cam)
            X = (gu - cx_r) * d / fx_r
            Y = (gv - cy_r) * d / fy_r
            Z = d
            N = H * W
            pts = torch.stack(
                [X.reshape(-1), Y.reshape(-1), Z.reshape(-1),
                 torch.ones(N, device=device)], 0
            )

            # ref 相机系 → world → src 相机系
            W2C_r = ref_cam.world_view_transform.T    # world→ref
            C2W_r = torch.inverse(W2C_r)              # ref→world
            W2C_s = src_cam.world_view_transform.T    # world→src
            pts_src = W2C_s @ (C2W_r @ pts)

            Xs, Ys, Zs = pts_src[0], pts_src[1], pts_src[2]
            valid_z = Zs > 0.01
            Zs_safe = Zs.clamp(min=1e-8)

            fx_s, fy_s, cx_s, cy_s = self._intr(src_cam)
            us = fx_s * Xs / Zs_safe + cx_s
            vs = fy_s * Ys / Zs_safe + cy_s
            un = (us / (W - 1)) * 2 - 1
            vn = (vs / (H - 1)) * 2 - 1
            in_range = ((un >= -1) & (un <= 1) &
                        (vn >= -1) & (vn <= 1) & valid_z)

            grid = torch.stack([un, vn], dim=-1).reshape(1, H, W, 2)
            sampled_depth = F.grid_sample(
                src_depth.unsqueeze(0), grid,
                mode="bilinear", padding_mode="zeros", align_corners=True,
            ).squeeze(0)

            sampled_mask = None
            if src_mask is not None:
                sampled_mask = F.grid_sample(
                    src_mask.unsqueeze(0), grid,
                    mode="nearest", padding_mode="zeros", align_corners=True,
                ).squeeze(0)

            expected_depth = Zs.reshape(1, H, W)
            valid = in_range.reshape(1, H, W).float()
            return sampled_depth, expected_depth, sampled_mask, valid

        except Exception:
            return None, None, None, None

    def _intr(self, cam):
        W, H = cam.image_width, cam.image_height
        fx = W / (2.0 * np.tan(cam.FoVx / 2.0))
        fy = H / (2.0 * np.tan(cam.FoVy / 2.0))
        return fx, fy, W / 2.0, H / 2.0