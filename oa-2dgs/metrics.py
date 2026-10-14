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

from pathlib import Path
import os
from PIL import Image
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as tf
from utils.loss_utils import ssim
from lpipsPyTorch import lpips
import json
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser


# ============================================================
# 前景版指标
# ============================================================
def psnr_masked(render, gt, mask, eps=1e-12):
    mask_c = mask.expand_as(render)
    n_fg = mask_c.sum().clamp(min=1.0)
    mse = ((render - gt) ** 2 * mask_c).sum() / n_fg
    return -10.0 * torch.log10(mse.clamp(min=eps))


def _gaussian_window(window_size, sigma, channel, device, dtype):
    coords = torch.arange(window_size, dtype=dtype, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    w2d = g[:, None] @ g[None, :]
    return w2d.expand(channel, 1, window_size, window_size).contiguous()


def _ssim_map(img1, img2, window_size=11, sigma=1.5):
    C = img1.size(1)
    window = _gaussian_window(window_size, sigma, C, img1.device, img1.dtype)
    pad = window_size // 2
    mu1 = F.conv2d(img1, window, padding=pad, groups=C)
    mu2 = F.conv2d(img2, window, padding=pad, groups=C)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = F.conv2d(img1 * img1, window, padding=pad, groups=C) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=pad, groups=C) - mu2_sq
    sigma12   = F.conv2d(img1 * img2, window, padding=pad, groups=C) - mu1_mu2
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    return ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
           ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))


def ssim_masked(render, gt, mask):
    s_map = _ssim_map(render, gt)
    mask_c = mask.expand_as(s_map)
    n_fg = mask_c.sum().clamp(min=1.0)
    return (s_map * mask_c).sum() / n_fg


def _bbox_from_mask(mask, padding=8, min_size=32):
    m = (mask[0, 0] > 0.5)
    H, W = m.shape
    if m.sum() == 0:
        return 0, H, 0, W
    ys = torch.where(m.any(dim=1))[0]
    xs = torch.where(m.any(dim=0))[0]
    y0, y1 = ys[0].item(), ys[-1].item() + 1
    x0, x1 = xs[0].item(), xs[-1].item() + 1
    y0, y1 = max(0, y0 - padding), min(H, y1 + padding)
    x0, x1 = max(0, x0 - padding), min(W, x1 + padding)
    if y1 - y0 < min_size:
        cy = (y0 + y1) // 2
        y0 = max(0, cy - min_size // 2); y1 = min(H, y0 + min_size)
    if x1 - x0 < min_size:
        cx = (x0 + x1) // 2
        x0 = max(0, cx - min_size // 2); x1 = min(W, x0 + min_size)
    return y0, y1, x0, x1


def lpips_masked(render, gt, mask, net_type='vgg'):
    y0, y1, x0, x1 = _bbox_from_mask(mask)
    return lpips(render[:, :, y0:y1, x0:x1],
                 gt[:, :, y0:y1, x0:x1],
                 net_type=net_type)


# ============================================================
# Mask 查找：按 stem 去原始 masks/ 里找
# ============================================================
def find_mask_path(mask_root, stem):
    """在 mask_root 下查找 stem.* 的文件。"""
    for ext in [".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"]:
        p = mask_root / (stem + ext)
        if p.exists():
            return p
    return None


def load_mask_for_image(mask_root, image_name, target_hw):
    """根据 image_name 加载并 resize mask，返回 [1,1,H,W] tensor 或 None。"""
    H, W = target_hw
    stem = Path(image_name).stem  # 兼容 image_name 里带或不带扩展名
    mpath = find_mask_path(mask_root, stem)
    if mpath is None:
        return None
    mask_img = Image.open(mpath).convert("L")
    if mask_img.size != (W, H):
        mask_img = mask_img.resize((W, H), Image.NEAREST)
    return tf.to_tensor(mask_img).unsqueeze(0).cuda()  # [1,1,H,W]


# ============================================================
# IO：renders/gt 按文件名顺序读，mask 按相机顺序对齐
# ============================================================
def readImagesWithMasks(renders_dir, gt_dir, mask_root, cameras):
    """
    cameras 与 renders_dir 中按 sorted(os.listdir) 的图片必须一一对应
    （这正是 export_image 的保存顺序）。
    """
    render_files = sorted(os.listdir(renders_dir))
    assert len(render_files) == len(cameras), \
        f"#renders ({len(render_files)}) != #cameras ({len(cameras)})"

    renders, gts, masks, image_names = [], [], [], []
    n_no_mask = 0
    for fname, cam in zip(render_files, cameras):
        render = tf.to_tensor(Image.open(renders_dir / fname)
                              ).unsqueeze(0)[:, :3, :, :].cuda()
        gt     = tf.to_tensor(Image.open(gt_dir / fname)
                              ).unsqueeze(0)[:, :3, :, :].cuda()
        H, W = render.shape[-2:]

        m = None
        if mask_root is not None:
            m = load_mask_for_image(mask_root, cam.image_name, (H, W))
            if m is None:
                n_no_mask += 1

        renders.append(render); gts.append(gt); masks.append(m)
        image_names.append(fname)

    if mask_root is not None and n_no_mask > 0:
        print(f"  [WARN] {n_no_mask}/{len(cameras)} 张图没找到 mask，"
              f"这些图将退化成全图指标。")
    return renders, gts, masks, image_names


# ============================================================
# Evaluate
# ============================================================
def evaluate(model_paths, source_path=None, mask_path=None, split="test"):
    mask_root = None
    if mask_path is not None:
        mask_root = Path(mask_path)
    elif source_path is not None:
        mask_root = Path(source_path) / "masks"
    if mask_root is not None and not mask_root.is_dir():
        print(f"[WARN] mask directory does not exist: {mask_root}, fallback to full-image metrics")
        mask_root = None

    cameras_cache = {}

    def get_cameras(model_path):
        if model_path in cameras_cache:
            return cameras_cache[model_path]
        from scene import Scene
        from gaussian_renderer import GaussianModel
        from arguments import ModelParams
        import sys

        sys.argv = [sys.argv[0], "-m", model_path]
        parser_in = ArgumentParser()
        mp = ModelParams(parser_in, sentinel=True)
        from arguments import get_combined_args

        args_in = get_combined_args(parser_in)
        dataset = mp.extract(args_in)
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=-1, shuffle=False)
        cams = {"train": scene.getTrainCameras(), "test": scene.getTestCameras()}
        cameras_cache[model_path] = cams
        return cams

    def evaluate_mode(scene_dir, use_mask):
        full_dict = {scene_dir: {}}
        per_view_dict = {scene_dir: {}}
        split_dir = Path(scene_dir) / split

        for method in os.listdir(split_dir):
            print("Method:", method)
            full_dict[scene_dir][method] = {}
            per_view_dict[scene_dir][method] = {}

            method_dir = split_dir / method
            gt_dir = method_dir / "gt"
            renders_dir = method_dir / "renders"

            if use_mask:
                cams_dict = get_cameras(scene_dir)
                cameras = cams_dict[split]
                print(f"  [INFO] Using foreground-only metrics, mask_root = {mask_root}")
                renders, gts, masks, image_names = readImagesWithMasks(
                    renders_dir, gt_dir, mask_root, cameras
                )
            else:
                print("  [INFO] Using full-image metrics")
                render_files = sorted(os.listdir(renders_dir))
                renders, gts, masks, image_names = [], [], [], []
                for fname in render_files:
                    renders.append(tf.to_tensor(Image.open(renders_dir / fname)).unsqueeze(0)[:, :3, :, :].cuda())
                    gts.append(tf.to_tensor(Image.open(gt_dir / fname)).unsqueeze(0)[:, :3, :, :].cuda())
                    masks.append(None)
                    image_names.append(fname)

            ssims, psnrs, lpipss = [], [], []
            for idx in tqdm(range(len(renders)), desc="  Metric eval"):
                m = masks[idx]
                if m is not None:
                    ssims.append(ssim_masked(renders[idx], gts[idx], m))
                    psnrs.append(psnr_masked(renders[idx], gts[idx], m))
                    lpipss.append(lpips_masked(renders[idx], gts[idx], m, net_type="vgg"))
                else:
                    ssims.append(ssim(renders[idx], gts[idx]))
                    psnrs.append(psnr(renders[idx], gts[idx]))
                    lpipss.append(lpips(renders[idx], gts[idx], net_type="vgg"))

            tag = " (FG)" if use_mask else ""
            print(f"  SSIM {tag}: {torch.tensor(ssims).mean():>12.7f}")
            print(f"  PSNR {tag}: {torch.tensor(psnrs).mean():>12.7f}")
            print(f"  LPIPS{tag}: {torch.tensor(lpipss).mean():>12.7f}\n")

            full_dict[scene_dir][method].update({
                "SSIM": torch.tensor(ssims).mean().item(),
                "PSNR": torch.tensor(psnrs).mean().item(),
                "LPIPS": torch.tensor(lpipss).mean().item(),
                "fg_only": use_mask,
            })
            per_view_dict[scene_dir][method].update({
                "SSIM": {n: float(v) for v, n in zip(ssims, image_names)},
                "PSNR": {n: float(v) for v, n in zip(psnrs, image_names)},
                "LPIPS": {n: float(v) for v, n in zip(lpipss, image_names)},
            })

        suffix = "_fg" if use_mask else ""
        with open(scene_dir + f"/results{suffix}.json", "w", encoding="utf-8") as fp:
            json.dump(full_dict[scene_dir], fp, indent=True)
        with open(scene_dir + f"/per_view{suffix}.json", "w", encoding="utf-8") as fp:
            json.dump(per_view_dict[scene_dir], fp, indent=True)

    for scene_dir in model_paths:
        try:
            print("Scene:", scene_dir)
            evaluate_mode(scene_dir, use_mask=False)
            if mask_root is not None:
                evaluate_mode(scene_dir, use_mask=True)
        except Exception as e:
            print("Unable to compute metrics for model", scene_dir, "->", e)
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    parser = ArgumentParser(description="Metrics with optional FG mask")
    parser.add_argument('--model_paths', '-m', required=True, nargs="+", type=str)
    parser.add_argument('--mask_path',  type=str, default=None,
                        help="原始 masks/ 目录路径，例如 /data/scene01/masks")
    parser.add_argument('--source_path', '-s', type=str, default=None,
                        help="数据根目录，将自动使用 <source_path>/masks/")
    parser.add_argument('--split', type=str, default="test",
                        choices=["train", "test"])
    args = parser.parse_args()
    evaluate(args.model_paths,
             source_path=args.source_path,
             mask_path=args.mask_path,
             split=args.split)

