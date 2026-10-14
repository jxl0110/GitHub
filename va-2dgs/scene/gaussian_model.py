#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# -----------------------------------------------------------------------
# Modified for plant-specific occlusion-aware densification:
#   - densify_and_prune_with_occlusion(): 遮挡感知 densify，只在前景内操作
#   - _project_gaussians_to_visibility(): 投影 Gaussian 到 visibility_map
#
# 修复记录 (FG-only training 版本):
#   1. 删除 ~gaussian_in_fg prune → 防止植株 Gaussian 被逐渐侵蚀消失
#   2. Split 后重新计算 grads/投影 → 修复 Clone 索引错位 bug
#   3. Aggressive prune 加三重保护条件 → 避免误删有效 Gaussian
# -----------------------------------------------------------------------

import torch
import numpy as np
from utils.general_utils import inverse_sigmoid, get_expon_lr_func, build_rotation
from torch import nn
import os
from utils.system_utils import mkdir_p
from plyfile import PlyData, PlyElement
from utils.sh_utils import RGB2SH
from simple_knn._C import distCUDA2
from utils.graphics_utils import BasicPointCloud
from utils.general_utils import strip_symmetric, build_scaling_rotation


class GaussianModel:

    def setup_functions(self):
        def build_covariance_from_scaling_rotation(center, scaling, scaling_modifier, rotation):
            RS = build_scaling_rotation(
                torch.cat([scaling * scaling_modifier, torch.ones_like(scaling)], dim=-1),
                rotation,
            ).permute(0, 2, 1)
            trans = torch.zeros((center.shape[0], 4, 4), dtype=torch.float, device="cuda")
            trans[:, :3, :3] = RS
            trans[:, 3, :3] = center
            trans[:, 3, 3] = 1
            return trans

        self.scaling_activation        = torch.exp
        self.scaling_inverse_activation = torch.log
        self.covariance_activation     = build_covariance_from_scaling_rotation
        self.opacity_activation        = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid
        self.rotation_activation       = torch.nn.functional.normalize

    def __init__(self, sh_degree: int):
        self.active_sh_degree = 0
        self.max_sh_degree    = sh_degree
        self._xyz             = torch.empty(0)
        self._features_dc     = torch.empty(0)
        self._features_rest   = torch.empty(0)
        self._scaling         = torch.empty(0)
        self._rotation        = torch.empty(0)
        self._opacity         = torch.empty(0)
        self.max_radii2D      = torch.empty(0)
        self.xyz_gradient_accum = torch.empty(0)
        self.denom            = torch.empty(0)
        self.optimizer        = None
        self.percent_dense    = 0
        self.spatial_lr_scale = 0
        self.setup_functions()

    def capture(self):
        return (
            self.active_sh_degree,
            self._xyz, self._features_dc, self._features_rest,
            self._scaling, self._rotation, self._opacity,
            self.max_radii2D, self.xyz_gradient_accum, self.denom,
            self.optimizer.state_dict(), self.spatial_lr_scale,
        )

    def restore(self, model_args, training_args):
        (self.active_sh_degree, self._xyz, self._features_dc, self._features_rest,
         self._scaling, self._rotation, self._opacity, self.max_radii2D,
         xyz_gradient_accum, denom, opt_dict, self.spatial_lr_scale) = model_args
        self.training_setup(training_args)
        self.xyz_gradient_accum = xyz_gradient_accum
        self.denom = denom
        self.optimizer.load_state_dict(opt_dict)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def get_scaling(self):
        return self.scaling_activation(self._scaling)

    @property
    def get_rotation(self):
        return self.rotation_activation(self._rotation)

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_features(self):
        return torch.cat((self._features_dc, self._features_rest), dim=1)

    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)

    def get_covariance(self, scaling_modifier=1):
        return self.covariance_activation(
            self.get_xyz, self.get_scaling, scaling_modifier, self._rotation
        )

    def oneupSHdegree(self):
        if self.active_sh_degree < self.max_sh_degree:
            self.active_sh_degree += 1

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def create_from_pcd(self, pcd: BasicPointCloud, spatial_lr_scale: float):
        self.spatial_lr_scale = spatial_lr_scale
        fused_point_cloud = torch.tensor(np.asarray(pcd.points)).float().cuda()
        fused_color = RGB2SH(torch.tensor(np.asarray(pcd.colors)).float().cuda())
        features = torch.zeros(
            (fused_color.shape[0], 3, (self.max_sh_degree + 1) ** 2)
        ).float().cuda()
        features[:, :3, 0] = fused_color
        features[:, 3:, 1:] = 0.0

        print("Number of points at initialisation : ", fused_point_cloud.shape[0])

        dist2 = torch.clamp_min(
            distCUDA2(torch.from_numpy(np.asarray(pcd.points)).float().cuda()),
            0.0000001,
        )
        scales    = torch.log(torch.sqrt(dist2))[..., None].repeat(1, 2)
        rots      = torch.rand((fused_point_cloud.shape[0], 4), device="cuda")
        opacities = self.inverse_opacity_activation(
            0.1 * torch.ones((fused_point_cloud.shape[0], 1),
                             dtype=torch.float, device="cuda")
        )

        self._xyz = nn.Parameter(fused_point_cloud.requires_grad_(True))
        self._features_dc = nn.Parameter(
            features[:, :, 0:1].transpose(1, 2).contiguous().requires_grad_(True)
        )
        self._features_rest = nn.Parameter(
            features[:, :, 1:].transpose(1, 2).contiguous().requires_grad_(True)
        )
        self._scaling  = nn.Parameter(scales.requires_grad_(True))
        self._rotation = nn.Parameter(rots.requires_grad_(True))
        self._opacity  = nn.Parameter(opacities.requires_grad_(True))
        self.max_radii2D = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    # ------------------------------------------------------------------
    # Training setup
    # ------------------------------------------------------------------

    def training_setup(self, training_args):
        self.percent_dense = training_args.percent_dense
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")

        l = [
            {"params": [self._xyz],
             "lr": training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {"params": [self._features_dc],
             "lr": training_args.feature_lr, "name": "f_dc"},
            {"params": [self._features_rest],
             "lr": training_args.feature_lr / 20.0, "name": "f_rest"},
            {"params": [self._opacity],
             "lr": training_args.opacity_lr, "name": "opacity"},
            {"params": [self._scaling],
             "lr": training_args.scaling_lr, "name": "scaling"},
            {"params": [self._rotation],
             "lr": training_args.rotation_lr, "name": "rotation"},
        ]

        self.optimizer = torch.optim.Adam(l, lr=0.0, eps=1e-15)
        self.xyz_scheduler_args = get_expon_lr_func(
            lr_init=training_args.position_lr_init * self.spatial_lr_scale,
            lr_final=training_args.position_lr_final * self.spatial_lr_scale,
            lr_delay_mult=training_args.position_lr_delay_mult,
            max_steps=training_args.position_lr_max_steps,
        )

    def update_learning_rate(self, iteration):
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "xyz":
                lr = self.xyz_scheduler_args(iteration)
                param_group["lr"] = lr
                return lr

    # ------------------------------------------------------------------
    # Save / Load
    # ------------------------------------------------------------------

    def construct_list_of_attributes(self):
        l = ["x", "y", "z", "nx", "ny", "nz"]
        for i in range(self._features_dc.shape[1] * self._features_dc.shape[2]):
            l.append("f_dc_{}".format(i))
        for i in range(self._features_rest.shape[1] * self._features_rest.shape[2]):
            l.append("f_rest_{}".format(i))
        l.append("opacity")
        for i in range(self._scaling.shape[1]):
            l.append("scale_{}".format(i))
        for i in range(self._rotation.shape[1]):
            l.append("rot_{}".format(i))
        return l

    def save_ply(self, path):
        mkdir_p(os.path.dirname(path))
        xyz      = self._xyz.detach().cpu().numpy()
        normals  = np.zeros_like(xyz)
        f_dc     = (self._features_dc.detach().transpose(1, 2)
                    .flatten(start_dim=1).contiguous().cpu().numpy())
        f_rest   = (self._features_rest.detach().transpose(1, 2)
                    .flatten(start_dim=1).contiguous().cpu().numpy())
        opacities = self._opacity.detach().cpu().numpy()
        scale    = self._scaling.detach().cpu().numpy()
        rotation = self._rotation.detach().cpu().numpy()

        dtype_full = [(a, "f4") for a in self.construct_list_of_attributes()]
        elements   = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate(
            (xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1
        )
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, "vertex")
        PlyData([el]).write(path)

    def reset_opacity(self):
        opacities_new = self.inverse_opacity_activation(
            torch.min(self.get_opacity, torch.ones_like(self.get_opacity) * 0.01)
        )
        optimizable_tensors = self.replace_tensor_to_optimizer(opacities_new, "opacity")
        self._opacity = optimizable_tensors["opacity"]

    def load_ply(self, path):
        plydata = PlyData.read(path)
        xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                        np.asarray(plydata.elements[0]["y"]),
                        np.asarray(plydata.elements[0]["z"])), axis=1)
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = sorted(
            [p.name for p in plydata.elements[0].properties
             if p.name.startswith("f_rest_")],
            key=lambda x: int(x.split("_")[-1]),
        )
        assert len(extra_f_names) == 3 * (self.max_sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        features_extra = features_extra.reshape(
            (features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1)
        )

        scale_names = sorted(
            [p.name for p in plydata.elements[0].properties
             if p.name.startswith("scale_")],
            key=lambda x: int(x.split("_")[-1]),
        )
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = sorted(
            [p.name for p in plydata.elements[0].properties
             if p.name.startswith("rot")],
            key=lambda x: int(x.split("_")[-1]),
        )
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        self._xyz = nn.Parameter(
            torch.tensor(xyz, dtype=torch.float, device="cuda").requires_grad_(True)
        )
        self._features_dc = nn.Parameter(
            torch.tensor(features_dc, dtype=torch.float, device="cuda")
            .transpose(1, 2).contiguous().requires_grad_(True)
        )
        self._features_rest = nn.Parameter(
            torch.tensor(features_extra, dtype=torch.float, device="cuda")
            .transpose(1, 2).contiguous().requires_grad_(True)
        )
        self._opacity = nn.Parameter(
            torch.tensor(opacities, dtype=torch.float, device="cuda").requires_grad_(True)
        )
        self._scaling = nn.Parameter(
            torch.tensor(scales, dtype=torch.float, device="cuda").requires_grad_(True)
        )
        self._rotation = nn.Parameter(
            torch.tensor(rots, dtype=torch.float, device="cuda").requires_grad_(True)
        )
        self.active_sh_degree = self.max_sh_degree

    # ------------------------------------------------------------------
    # Optimizer helpers
    # ------------------------------------------------------------------

    def replace_tensor_to_optimizer(self, tensor, name):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            if group["name"] == name:
                stored_state = self.optimizer.state.get(group["params"][0], None)
                stored_state["exp_avg"]    = torch.zeros_like(tensor)
                stored_state["exp_avg_sq"] = torch.zeros_like(tensor)
                del self.optimizer.state[group["params"][0]]
                group["params"][0] = nn.Parameter(tensor.requires_grad_(True))
                self.optimizer.state[group["params"][0]] = stored_state
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def _prune_optimizer(self, mask):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            stored_state = self.optimizer.state.get(group["params"][0], None)
            if stored_state is not None:
                stored_state["exp_avg"]    = stored_state["exp_avg"][mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][mask]
                del self.optimizer.state[group["params"][0]]
                group["params"][0] = nn.Parameter(
                    group["params"][0][mask].requires_grad_(True)
                )
                self.optimizer.state[group["params"][0]] = stored_state
                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(
                    group["params"][0][mask].requires_grad_(True)
                )
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    def prune_points(self, mask):
        valid_points_mask   = ~mask
        optimizable_tensors = self._prune_optimizer(valid_points_mask)
        self._xyz           = optimizable_tensors["xyz"]
        self._features_dc   = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity       = optimizable_tensors["opacity"]
        self._scaling       = optimizable_tensors["scaling"]
        self._rotation      = optimizable_tensors["rotation"]
        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]
        self.denom          = self.denom[valid_points_mask]
        self.max_radii2D    = self.max_radii2D[valid_points_mask]

    def cat_tensors_to_optimizer(self, tensors_dict):
        optimizable_tensors = {}
        for group in self.optimizer.param_groups:
            assert len(group["params"]) == 1
            extension_tensor = tensors_dict[group["name"]]
            stored_state = self.optimizer.state.get(group["params"][0], None)
            if stored_state is not None:
                stored_state["exp_avg"] = torch.cat(
                    (stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0
                )
                stored_state["exp_avg_sq"] = torch.cat(
                    (stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0
                )
                del self.optimizer.state[group["params"][0]]
                group["params"][0] = nn.Parameter(
                    torch.cat((group["params"][0], extension_tensor), dim=0)
                    .requires_grad_(True)
                )
                self.optimizer.state[group["params"][0]] = stored_state
                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(
                    torch.cat((group["params"][0], extension_tensor), dim=0)
                    .requires_grad_(True)
                )
                optimizable_tensors[group["name"]] = group["params"][0]
        return optimizable_tensors

    # ------------------------------------------------------------------
    # Densification helpers
    # ------------------------------------------------------------------

    def densification_postfix(
        self, new_xyz, new_features_dc, new_features_rest,
        new_opacities, new_scaling, new_rotation,
    ):
        d = {
            "xyz": new_xyz, "f_dc": new_features_dc,
            "f_rest": new_features_rest, "opacity": new_opacities,
            "scaling": new_scaling, "rotation": new_rotation,
        }
        optimizable_tensors = self.cat_tensors_to_optimizer(d)
        self._xyz           = optimizable_tensors["xyz"]
        self._features_dc   = optimizable_tensors["f_dc"]
        self._features_rest = optimizable_tensors["f_rest"]
        self._opacity       = optimizable_tensors["opacity"]
        self._scaling       = optimizable_tensors["scaling"]
        self._rotation      = optimizable_tensors["rotation"]
        self.xyz_gradient_accum = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.denom          = torch.zeros((self.get_xyz.shape[0], 1), device="cuda")
        self.max_radii2D    = torch.zeros((self.get_xyz.shape[0]), device="cuda")

    def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
        n_init_points = self.get_xyz.shape[0]
        padded_grad = torch.zeros((n_init_points), device="cuda")
        padded_grad[: grads.shape[0]] = grads.squeeze()
        selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)
        selected_pts_mask = torch.logical_and(
            selected_pts_mask,
            torch.max(self.get_scaling, dim=1).values > self.percent_dense * scene_extent,
        )

        stds = self.get_scaling[selected_pts_mask].repeat(N, 1)
        stds = torch.cat([stds, 0 * torch.ones_like(stds[:, :1])], dim=-1)
        means = torch.zeros_like(stds)
        samples = torch.normal(mean=means, std=stds)
        rots = build_rotation(self._rotation[selected_pts_mask]).repeat(N, 1, 1)
        new_xyz = (
            torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1)
            + self.get_xyz[selected_pts_mask].repeat(N, 1)
        )
        new_scaling = self.scaling_inverse_activation(
            self.get_scaling[selected_pts_mask].repeat(N, 1) / (0.8 * N)
        )
        new_rotation     = self._rotation[selected_pts_mask].repeat(N, 1)
        new_features_dc  = self._features_dc[selected_pts_mask].repeat(N, 1, 1)
        new_features_rest= self._features_rest[selected_pts_mask].repeat(N, 1, 1)
        new_opacity      = self._opacity[selected_pts_mask].repeat(N, 1)

        self.densification_postfix(
            new_xyz, new_features_dc, new_features_rest,
            new_opacity, new_scaling, new_rotation,
        )
        prune_filter = torch.cat(
            (selected_pts_mask,
             torch.zeros(N * selected_pts_mask.sum(), device="cuda", dtype=bool))
        )
        self.prune_points(prune_filter)

    def densify_and_clone(self, grads, grad_threshold, scene_extent):
        selected_pts_mask = torch.where(
            torch.norm(grads, dim=-1) >= grad_threshold, True, False
        )
        selected_pts_mask = torch.logical_and(
            selected_pts_mask,
            torch.max(self.get_scaling, dim=1).values
            <= self.percent_dense * scene_extent,
        )
        new_xyz          = self._xyz[selected_pts_mask]
        new_features_dc  = self._features_dc[selected_pts_mask]
        new_features_rest= self._features_rest[selected_pts_mask]
        new_opacities    = self._opacity[selected_pts_mask]
        new_scaling      = self._scaling[selected_pts_mask]
        new_rotation     = self._rotation[selected_pts_mask]
        self.densification_postfix(
            new_xyz, new_features_dc, new_features_rest,
            new_opacities, new_scaling, new_rotation,
        )

    # ------------------------------------------------------------------
    # Original densify_and_prune (kept for compatibility, used <7k iter)
    # ------------------------------------------------------------------

    def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size):
        grads = self.xyz_gradient_accum / self.denom
        grads[grads.isnan()] = 0.0

        self.densify_and_clone(grads, max_grad, extent)
        self.densify_and_split(grads, max_grad, extent)

        prune_mask = (self.get_opacity < min_opacity).squeeze()
        if max_screen_size:
            big_points_vs = self.max_radii2D > max_screen_size
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * extent
            prune_mask = torch.logical_or(
                torch.logical_or(prune_mask, big_points_vs), big_points_ws
            )
        self.prune_points(prune_mask)
        torch.cuda.empty_cache()

    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(
            viewspace_point_tensor.grad[update_filter], dim=-1, keepdim=True
        )
        self.denom[update_filter] += 1

    # ==================================================================
    # ★ Plant-specific occlusion-aware densification (FG-only 修复版)
    #
    # 修复内容：
    #   1. ★ 移除 ~gaussian_in_fg prune
    #      原代码在 Step4 里有 prune_mask |= ~gaussian_in_fg，
    #      这会把每次训练视角 mask 外的所有 Gaussian 全部删掉，
    #      导致植株 Gaussian 被单视角误判后持续侵蚀直至消失。
    #
    #   2. ★ Split 后重新计算 grads 和投影
    #      Split+prune 改变了 Gaussian 数量和顺序，
    #      继续用旧的 grads_norm/gaussian_in_fg 做 Clone 会导致索引错位。
    #
    #   3. ★ Aggressive prune 加三重保护
    #      低可见性 AND 低不透明度 AND 极小尺寸，三重条件才触发，
    #      大幅降低误删概率。
    # ==================================================================
    def densify_and_prune_with_occlusion(
            self,
            max_grad,
            visibility_map,   # (1, H, W)
            fg_mask,          # (1, H, W)
            camera,
            scene_extent,
            occlusion_boost: float = 1.5,
            size_threshold=None,
            min_opacity: float = 0.005,
    ):
        # ==================== Step 1: 预计算 ====================
        grads = self.xyz_gradient_accum / self.denom.clamp(min=1)
        grads[grads.isnan()] = 0.0
        grads_norm = torch.norm(grads, dim=-1)   # (N,)

        gaussian_vis   = self._project_gaussians_to_visibility(camera, visibility_map)
        gaussian_in_fg = self._project_gaussians_to_visibility(camera, fg_mask) > 0.5

        # 背景 Gaussian 的可见性不做调整（强制=1）
        effective_vis = torch.where(
            gaussian_in_fg,
            gaussian_vis,
            torch.ones_like(gaussian_vis),
        )

        # 低可见性 → 更高阈值（更难 densify，避免在遮挡区过度增殖）
        adaptive_threshold = max_grad * (
            1.0 + (1.0 - effective_vis) * (occlusion_boost - 1.0)
        )

        # ==================== Step 2: Split（只在前景内） ====================
        split_mask = (
            (grads_norm >= adaptive_threshold) &
            (self.get_scaling.max(dim=1).values > self.percent_dense * scene_extent) &
            gaussian_in_fg   # ★ 只 split 前景内 Gaussian
        )

        if split_mask.sum() > 0:
            N = 2
            stds     = self.get_scaling[split_mask].repeat(N, 1)
            stds     = torch.cat([stds, torch.zeros_like(stds[:, :1])], dim=-1)
            samples  = torch.normal(mean=torch.zeros_like(stds), std=stds)
            rots_mat = build_rotation(self._rotation[split_mask]).repeat(N, 1, 1)
            new_xyz  = (
                torch.bmm(rots_mat, samples.unsqueeze(-1)).squeeze(-1)
                + self.get_xyz[split_mask].repeat(N, 1)
            )
            new_scaling      = self.scaling_inverse_activation(
                self.get_scaling[split_mask].repeat(N, 1) / (0.8 * N)
            )
            new_rotation     = self._rotation[split_mask].repeat(N, 1)
            new_features_dc  = self._features_dc[split_mask].repeat(N, 1, 1)
            new_features_rest= self._features_rest[split_mask].repeat(N, 1, 1)
            new_opacity      = self._opacity[split_mask].repeat(N, 1)

            self.densification_postfix(
                new_xyz, new_features_dc, new_features_rest,
                new_opacity, new_scaling, new_rotation,
            )
            prune_filter = torch.cat((
                split_mask,
                torch.zeros(N * split_mask.sum(), device="cuda", dtype=bool),
            ))
            self.prune_points(prune_filter)

        # ==================== Step 3: Clone（只在前景内） ====================
        # ★ 修复：Split+prune 之后 Gaussian 数量/顺序已变，必须重新计算
        grads_c = self.xyz_gradient_accum / self.denom.clamp(min=1)
        grads_c[grads_c.isnan()] = 0.0
        grads_norm_c = torch.norm(grads_c, dim=-1)

        gaussian_vis_c   = self._project_gaussians_to_visibility(camera, visibility_map)
        gaussian_in_fg_c = self._project_gaussians_to_visibility(camera, fg_mask) > 0.5

        effective_vis_c   = torch.where(
            gaussian_in_fg_c, gaussian_vis_c, torch.ones_like(gaussian_vis_c)
        )
        adaptive_thresh_c = max_grad * (
            1.0 + (1.0 - effective_vis_c) * (occlusion_boost - 1.0)
        )

        clone_mask = (
            (grads_norm_c >= adaptive_thresh_c) &
            (self.get_scaling.max(dim=1).values <= self.percent_dense * scene_extent) &
            gaussian_in_fg_c   # ★ 只 clone 前景内 Gaussian
        )

        if clone_mask.sum() > 0:
            clone_idx = torch.where(clone_mask)[0]
            self.densification_postfix(
                self._xyz[clone_idx],
                self._features_dc[clone_idx],
                self._features_rest[clone_idx],
                self._opacity[clone_idx],
                self._scaling[clone_idx],
                self._rotation[clone_idx],
            )

        # ==================== Step 4: Prune ====================
        # ★ 基础 prune：全体 Gaussian 中低不透明度的删除
        prune_mask = (self.get_opacity < min_opacity).squeeze()

        # ★ 修复：完全移除 ~gaussian_in_fg 的 prune！
        #   原因：单视角投影的 fg_mask 不可靠，会把植株边缘 Gaussian 误判为背景。
        #   背景 Gaussian 由于 bg_weight=0 无梯度，会自然衰减到低不透明度后被基础 prune 清除。

        # ★ Aggressive prune：三重保护条件，只删"真正无用"的 Gaussian
        gaussian_vis_p   = self._project_gaussians_to_visibility(camera, visibility_map)
        gaussian_in_fg_p = self._project_gaussians_to_visibility(camera, fg_mask) > 0.5

        aggressive_prune = (
            (gaussian_vis_p < 0.3) &                                         # 严重遮挡
            (self.get_opacity.squeeze() < 0.01) &                            # 几乎透明
            (self.get_scaling.max(dim=1).values < 0.001 * scene_extent) &    # 尺寸极小
            gaussian_in_fg_p                                                  # 只在前景内
        )
        prune_mask = prune_mask | aggressive_prune

        # 尺寸 prune
        if size_threshold is not None:
            big_points_vs = self.max_radii2D > size_threshold
            big_points_ws = self.get_scaling.max(dim=1).values > 0.1 * scene_extent
            prune_mask = prune_mask | big_points_vs | big_points_ws

        self.prune_points(prune_mask)
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Helper: project each Gaussian center to 2D and sample visibility
    # ------------------------------------------------------------------

    def _project_gaussians_to_visibility(self, camera, visibility_map):
        """
        把每个 Gaussian 中心投影到 visibility_map，采样对应像素的可见性值。
        返回 (N,) 的 tensor，出界或相机后方的点返回 1.0（不调整）。
        """
        import numpy as np

        N      = self._xyz.shape[0]
        device = self._xyz.device

        try:
            W2C  = camera.world_view_transform.T          # (4,4)
            xyz_h = torch.cat([self._xyz,
                                torch.ones(N, 1, device=device)], dim=1)  # (N,4)
            xyz_cam = (W2C @ xyz_h.T).T                   # (N,4)

            valid_z = xyz_cam[:, 2] > 0.01

            fx = camera.image_width  / (2.0 * np.tan(camera.FoVx / 2.0))
            fy = camera.image_height / (2.0 * np.tan(camera.FoVy / 2.0))
            cx = camera.image_width  / 2.0
            cy = camera.image_height / 2.0

            z_safe = xyz_cam[:, 2].clamp(min=1e-8)
            u = fx * xyz_cam[:, 0] / z_safe + cx
            v = fy * xyz_cam[:, 1] / z_safe + cy

            H, W = visibility_map.shape[1], visibility_map.shape[2]
            un = (u / (W - 1)) * 2 - 1
            vn = (v / (H - 1)) * 2 - 1

            in_range = (un >= -1) & (un <= 1) & (vn >= -1) & (vn <= 1) & valid_z

            grid    = torch.stack([un, vn], dim=-1).unsqueeze(0).unsqueeze(0)  # (1,1,N,2)
            vis_exp = visibility_map.unsqueeze(0)                               # (1,1,H,W)
            sampled = torch.nn.functional.grid_sample(
                vis_exp, grid,
                mode='bilinear', padding_mode='border', align_corners=True,
            ).squeeze()   # (N,)

            return torch.where(in_range, sampled, torch.ones_like(sampled))

        except Exception as e:
            print(f"[Warning] _project_gaussians_to_visibility failed: {e}")
            return torch.ones(N, device=device)

    @torch.no_grad()
    def prune_background_by_multiview_mask(
            self,
            cameras,  # List[Camera],建议传所有训练相机
            fg_threshold: float = 0.5,  # 单视角内被判前景的阈值
            vote_ratio: float = 0.5,  # 至少多少比例的视角判为前景才保留
            min_observations: int = 3,  # 至少被多少视角观察到才算"可判定"
    ):
        """
        多视角共识 prune:把"绝大多数视角都判为背景"的 Gaussian 删掉。

        Args:
            cameras: 提供 fg_mask 的相机列表(没有 fg_mask 的会被跳过)
            fg_threshold: grid_sample 采到的 mask 值 > 此阈值算前景
            vote_ratio: fg 票数 / 有效观察数 > 此比例则保留
            min_observations: 投影在画面内 + Z>0 的相机数,少于此数视为
                              "信息不足",保守保留(默认保留)
        """
        N = self._xyz.shape[0]
        device = self._xyz.device

        fg_votes = torch.zeros(N, device=device)
        valid_obs = torch.zeros(N, device=device)

        cams_used = 0
        for cam in cameras:
            fg_mask = getattr(cam, "fg_mask", None)
            if fg_mask is None:
                continue
            fg_mask = fg_mask.to(device)  # (1, H, W)

            # 复用已有的投影函数
            sampled = self._project_gaussians_to_visibility(cam, fg_mask)
            # 投影出界的点会返回 1.0(见 _project_gaussians_to_visibility),
            # 这些点不能算作"观察到了"。我们需要单独算 in_range:
            in_range = self._compute_in_range(cam)  # 见下面

            is_fg = (sampled > fg_threshold).float()
            fg_votes += is_fg * in_range
            valid_obs += in_range
            cams_used += 1

        if cams_used == 0:
            print("[WARN] 没有任何相机带 fg_mask,跳过背景 prune")
            return

        # 决策:
        #  - 观察次数不足 → 保留(保守)
        #  - 观察次数够 → fg 比例 < vote_ratio 则删除
        enough_obs = valid_obs >= min_observations
        fg_ratio = fg_votes / valid_obs.clamp(min=1)
        is_background = enough_obs & (fg_ratio < vote_ratio)

        print(f"[INFO] Multiview bg prune: {is_background.sum().item()} / {N} "
              f"Gaussians removed ({cams_used} cameras used)")

        self.prune_points(is_background)
        torch.cuda.empty_cache()

    @torch.no_grad()
    def _compute_in_range(self, camera):
        """复用 _project_gaussians_to_visibility 的几何部分,只返回 in_range 0/1。"""
        import numpy as np
        N = self._xyz.shape[0]
        device = self._xyz.device

        W2C = camera.world_view_transform.T
        xyz_h = torch.cat([self._xyz, torch.ones(N, 1, device=device)], dim=1)
        xyz_cam = (W2C @ xyz_h.T).T

        valid_z = xyz_cam[:, 2] > 0.01
        fx = camera.image_width / (2.0 * np.tan(camera.FoVx / 2.0))
        fy = camera.image_height / (2.0 * np.tan(camera.FoVy / 2.0))
        cx = camera.image_width / 2.0
        cy = camera.image_height / 2.0
        z_safe = xyz_cam[:, 2].clamp(min=1e-8)
        u = fx * xyz_cam[:, 0] / z_safe + cx
        v = fy * xyz_cam[:, 1] / z_safe + cy
        H, W = camera.image_height, camera.image_width
        in_range = ((u >= 0) & (u <= W - 1) &
                    (v >= 0) & (v <= H - 1) & valid_z)
        return in_range.float()