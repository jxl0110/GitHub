import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# 读取数据
data = pd.read_excel("phenotype_data.xlsx")

# 选择需要绘制的表型参数
trait_name = "Leaf Length"
methods = ["2DGS", "3DGS", "VA-2DGS"]

fig, axes = plt.subplots(1, 3, figsize=(12, 4))

for ax, method in zip(axes, methods):
    subset = data[
        (data["Trait"] == trait_name) &
        (data["Method"] == method)
    ]

    x = subset["GT"].to_numpy()
    y = subset["Predicted"].to_numpy()

    # 计算评价指标
    mae = mean_absolute_error(x, y)
    rmse = np.sqrt(mean_squared_error(x, y))
    r2 = r2_score(x, y)

    # 确定坐标范围
    lower = min(x.min(), y.min())
    upper = max(x.max(), y.max())
    margin = (upper - lower) * 0.05
    limits = [lower - margin, upper + margin]

    # 蓝色散点
    ax.scatter(
        x,
        y,
        color="#2878B5",
        edgecolor="white",
        linewidth=0.6,
        s=45,
        alpha=0.85
    )

    # 红色1:1参考线
    ax.plot(
        limits,
        limits,
        color="#D73027",
        linewidth=1.8,
        label="1:1 line"
    )

    # 标注指标
    ax.text(
        0.05,
        0.95,
        f"MAE = {mae:.2f}\n"
        f"RMSE = {rmse:.2f}\n"
        f"$R^2$ = {r2:.3f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10
    )

    ax.set_xlim(limits)
    ax.set_ylim(limits)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(method)
    ax.set_xlabel("Reference Measurement (cm)")
    ax.set_ylabel("Reconstructed Measurement (cm)")
    ax.grid(alpha=0.20)

plt.tight_layout()
plt.savefig(
    "leaf_length_parity_plot.png",
    dpi=600,
    bbox_inches="tight"
)
plt.show()