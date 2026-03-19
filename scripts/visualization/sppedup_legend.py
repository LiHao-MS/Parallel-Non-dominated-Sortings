import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import os

# ================= 配置 =================
OUTPUT_DIR = "./data/cuda/comparison_plots/speedup_legends"
FONT_ENGLISH = "Times New Roman"

ALGO_PALETTE = {
    "BiSplit (Ours)": "#1f77b4",
    "TileWise (Ours)": "#d62728",
    "EvoX (GPU)": "#2ca02c",
    "Pymoo (CPU)": "#9467bd",
}

ALGO_MARKERS = {
    "BiSplit (Ours)": "o",
    "TileWise (Ours)": "s",
    "EvoX (GPU)": "^",
    "Pymoo (CPU)": "D",
}

# 配置跨族字体列表：英文用 Times New Roman，中文用 SimSun
plt.rcParams["font.family"] = ["Times New Roman", "SimSun"]


def export_legend(orientation, filename):
    # 创建虚拟句柄
    handles = []
    labels = []

    for algo_name, color in ALGO_PALETTE.items():
        # 完全复刻主图风格
        line = mlines.Line2D(
            [],
            [],
            color=color,
            marker=ALGO_MARKERS[algo_name],
            markersize=12,  # 图例里的点稍微大一点，看得清楚
            markeredgecolor="white",
            markeredgewidth=1.5,
            linewidth=2.5,
            linestyle="-",
            label=algo_name,
        )
        handles.append(line)
        labels.append(algo_name)

    # 创建画布
    fig = plt.figure(figsize=(10, 10))  # 尺寸大一点防止切断

    # 布局设置
    if orientation == "horizontal":
        ncol = len(handles)
    else:
        ncol = 1

    legend = fig.legend(
        handles,
        labels,
        loc="center",
        ncol=ncol,
        frameon=False,
        columnspacing=1.5,  # 列间距
        labelspacing=1.2,  # 行间距
        prop={"family": FONT_ENGLISH, "size": 16},
    )

    # 保存逻辑
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_path = os.path.join(OUTPUT_DIR, f"{filename}.svg")

    # 裁剪保存
    fig.canvas.draw()
    bbox = legend.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    # 增加一点Padding
    bbox.x0 -= 0.1
    bbox.y0 -= 0.1
    bbox.x1 += 0.1
    bbox.y1 += 0.1

    fig.savefig(save_path, dpi="figure", bbox_inches=bbox, format="svg")
    print(f"Saved legend: {save_path}")
    plt.close()


if __name__ == "__main__":
    export_legend("horizontal", "legend_horizontal")
    export_legend("vertical", "legend_vertical")
