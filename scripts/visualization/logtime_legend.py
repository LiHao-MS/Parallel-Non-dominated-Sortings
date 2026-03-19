import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import os

# =================配置区域=================
OUTPUT_DIR = "./data/cuda/comparison_plots/logtime_legends"
FONT_ENGLISH = "Times New Roman"

ALGO_PALETTE = {
    "HMP-NDSort": "#1f77b4",
    "ITP-NDSort": "#d62728",
    "EvoX": "#2ca02c",
    "Pymoo": "#9467bd",
}

ALGO_MARKERS = {
    "HMP-NDSort": "o",
    "ITP-NDSort": "s",
    "EvoX": "^",
    "Pymoo": "D",
}

# 配置跨族字体列表：英文用 Times New Roman，中文用 SimSun
plt.rcParams["font.family"] = ["Times New Roman", "SimSun"]


def export_legend(orientation="horizontal", filename="legend"):
    """
    生成独立的图例文件
    orientation: 'horizontal' (横排) 或 'vertical' (竖排)
    """
    # 创建虚拟的线条句柄（Handle）
    handles = []
    labels = []

    for algo_name, color in ALGO_PALETTE.items():
        marker = ALGO_MARKERS[algo_name]
        # 创建完全复刻主图风格的 Line2D 对象
        line = mlines.Line2D(
            [],
            [],
            color=color,
            marker=marker,
            markersize=10,
            markeredgecolor="white",
            markeredgewidth=1.5,
            linewidth=2.5,
            linestyle="-",
            label=algo_name,
        )
        handles.append(line)
        labels.append(algo_name)

    # 创建一个空的 Figure
    fig = plt.figure(figsize=(10, 1))  # 尺寸不重要，后面会 bbox_inches='tight'

    # 根据方向配置参数
    if orientation == "horizontal":
        ncol = len(handles)  # 一行排完
    else:
        ncol = 1  # 一列排完

    # 创建图例
    legend = fig.legend(
        handles,
        labels,
        loc="center",
        ncol=ncol,
        frameon=False,  # 去掉边框
        prop={"family": FONT_ENGLISH, "size": 14},  # 字体设置
    )

    # 保存图例
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_path = os.path.join(OUTPUT_DIR, f"{filename}_{orientation}.svg")

    # 关键黑科技：只保存 Legend 部分
    def export_legend_artist(legend, filename):
        fig = legend.figure
        fig.canvas.draw()
        bbox = legend.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
        # 稍微扩大一点 bbox 防止边缘被切
        bbox.x0 -= 0.1
        bbox.y0 -= 0.1
        bbox.x1 += 0.1
        bbox.y1 += 0.1
        fig.savefig(filename, dpi="figure", bbox_inches=bbox, format="svg")

    export_legend_artist(legend, save_path)
    print(f"Saved independent legend: {save_path}")
    plt.close()


if __name__ == "__main__":
    # 生成横排图例
    export_legend(orientation="horizontal")
    # 生成竖排图例
    export_legend(orientation="vertical")
