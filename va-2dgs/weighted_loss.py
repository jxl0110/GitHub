# -----------------------------------------------------------------------
# Mask-guided loss for 2DGS plant reconstruction.
# FG-only: 只在前景 mask 内计算 loss，背景像素完全排除。
# 学术依据: Gaussian Grouping (ECCV 2024), object-centric NeRF masking.
# -----------------------------------------------------------------------
import torch

try:
    from pytorch_msssim import ssim as ssim_func
    _MSSSIM_AVAILABLE = True
except ImportError:
    _MSSSIM_AVAILABLE = False


def masked_loss(rendered, gt, fg_mask=None, bg_weight=0.0, lambda_ssim=0.2):
    """
    Args:
        rendered   : (3, H, W)  渲染输出
        gt         : (3, H, W)  GT 图像
        fg_mask    : (1, H, W)  前景=1，背景=0；None 时退化为全图 loss
        bg_weight  : float      背景权重，默认 0.0 → 背景完全不参与 loss
        lambda_ssim: float      SSIM 损失权重
    Returns:
        loss      : scalar
        loss_dict : {"L_l1": float, "L_ssim": float}
    """
    if fg_mask is not None:
        # bg_weight=0.0 时背景像素权重为 0，完全不贡献梯度
        weight = fg_mask + (1.0 - fg_mask) * bg_weight   # (1,H,W)
    else:
        weight = torch.ones(
            1, rendered.shape[1], rendered.shape[2], device=rendered.device
        )

    # ---- Weighted L1，归一化到前景像素数 ----
    l1 = torch.abs(rendered - gt)                          # (3,H,W)
    weighted_l1 = (l1 * weight).sum() / (weight.sum() + 1e-6)

    # ---- SSIM，只在前景区域内计算 ----
    if _MSSSIM_AVAILABLE and lambda_ssim > 0:
        if fg_mask is not None:
            # 背景区域用 GT 填充，避免背景边界污染 SSIM 滑动窗口
            blended = rendered * fg_mask + gt * (1.0 - fg_mask)
        else:
            blended = rendered
        ssim_val = ssim_func(
            blended.unsqueeze(0), gt.unsqueeze(0),
            data_range=1.0, size_average=True,
        )
        ssim_loss = 1.0 - ssim_val
    else:
        ssim_loss = torch.tensor(0.0, device=rendered.device)

    loss = (1.0 - lambda_ssim) * weighted_l1 + lambda_ssim * ssim_loss

    return loss, {
        "L_l1":   weighted_l1.item(),
        "L_ssim": ssim_loss.item() if isinstance(ssim_loss, torch.Tensor)
                  else float(ssim_loss),
    }