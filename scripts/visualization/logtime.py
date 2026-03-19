import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns

# =================配置区域=================
# 输入文件路径
JSON_FILES = {
    "cuda_versions": "./data/cuda/benchmark_results.json",
    "other_baselines": "./data/cuda/nds_benchmark.json",
}
OUTPUT_DIR = "./data/cuda/comparison_plots"
FONT_CHINESE = "SimSun"
FONT_ENGLISH = "Times New Roman"

# 算法名称美化映射
ALGO_MAP = {
    "ndsort_bisplit": "BiSplit (Ours)",
    "ndsort_tilewise": "TileWise (Ours)",
    "evox_cuda": "EvoX (GPU)",
    "pymoo_cpu": "Pymoo (CPU)",
}

# 视觉风格定义
ALGO_PALETTE = {
    "BiSplit (Ours)": "#1f77b4",  # 经典蓝
    "TileWise (Ours)": "#d62728",  # 砖红
    "EvoX (GPU)": "#2ca02c",  # 森林绿
    "Pymoo (CPU)": "#9467bd",  # 紫色
}

ALGO_MARKERS = {
    "BiSplit (Ours)": "o",
    "TileWise (Ours)": "s",
    "EvoX (GPU)": "^",
    "Pymoo (CPU)": "D",
}
# 这里只列出修改过的函数


def set_academic_style():
    """设置符合学术发表标准的绘图风格"""
    sns.set_style("ticks")

    # 配置跨族字体列表：英文用 Times New Roman，中文用 SimSun
    plt.rcParams["font.family"] = ["Times New Roman", "SimSun"]
    plt.rcParams["axes.unicode_minus"] = False

    # 线条与标记配置
    plt.rcParams["lines.linewidth"] = 2  # 线宽
    plt.rcParams["lines.markersize"] = 9  # 标记点变大
    plt.rcParams["lines.markeredgewidth"] = 1.5  # 标记点边缘加粗

    # 坐标轴配置
    plt.rcParams["axes.linewidth"] = 1.5  # 坐标轴边框加粗
    plt.rcParams["xtick.major.width"] = 1.5
    plt.rcParams["ytick.major.width"] = 1.5
    plt.rcParams["xtick.minor.width"] = 1.0
    plt.rcParams["ytick.minor.width"] = 1.0
    plt.rcParams["xtick.direction"] = "in"
    plt.rcParams["ytick.direction"] = "in"

    # 字体大小配置
    plt.rcParams["axes.labelsize"] = 16
    plt.rcParams["xtick.labelsize"] = 14
    plt.rcParams["ytick.labelsize"] = 14
    plt.rcParams["legend.fontsize"] = 13
    plt.rcParams["figure.titlesize"] = 18

    # PDF/PS 字体嵌入
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42


def load_and_merge_data():
    all_records = []
    for key, path in JSON_FILES.items():
        if not os.path.exists(path):
            print(f"Warning: File not found: {path}")
            continue

        with open(path, "r") as f:
            raw_data = json.load(f)

        for algo_name, dim_data in raw_data.items():
            pretty_name = ALGO_MAP.get(algo_name, algo_name)
            for d_str, pop_data in dim_data.items():
                d = int(d_str)
                for n_str, metrics in pop_data.items():
                    n = int(n_str)
                    times = metrics.get("all_times", [])
                    for t in times:
                        all_records.append(
                            {
                                "Algorithm": pretty_name,
                                "Dimension": d,
                                "Population": n,
                                "Time(ms)": t,
                            }
                        )
    return pd.DataFrame(all_records)


def remove_outliers(df, column, by_columns):
    cleaned_df = pd.DataFrame()
    grouped = df.groupby(by_columns)
    for _, group in grouped:
        Q1 = group[column].quantile(0.25)
        Q3 = group[column].quantile(0.75)
        IQR = Q3 - Q1
        mask = (group[column] >= (Q1 - 1.5 * IQR)) & (group[column] <= (Q3 + 1.5 * IQR))
        cleaned_df = pd.concat([cleaned_df, group[mask]])
    return cleaned_df


def save_plot(filename, subfolder):
    path = os.path.join(OUTPUT_DIR, subfolder)
    os.makedirs(path, exist_ok=True)
    full_path = os.path.join(path, filename)
    # 变更：只保存 SVG
    plt.savefig(full_path + ".svg", bbox_inches="tight", format="svg")
    print(f"Saved: {full_path}.svg")
    plt.close()


def plot_comparison_time_vs_pop(df):
    target_dims = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    available_dims = sorted(df["Dimension"].unique())
    target_dims = [d for d in target_dims if d in available_dims]

    for dim in target_dims:
        subset = df[df["Dimension"] == dim]
        plt.figure(figsize=(8, 6))

        ax = sns.lineplot(
            data=subset,
            x="Population",
            y="Time(ms)",
            hue="Algorithm",
            style="Algorithm",
            palette=ALGO_PALETTE,
            markers=ALGO_MARKERS,
            dashes=False,
            errorbar=("ci", 95),
            markersize=10,
            markeredgecolor="white",
            markeredgewidth=1.5,
            err_kws={"linewidth": 1.5},
            legend=False,  # 变更：移除图例
        )

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("种群规模", fontname=FONT_CHINESE)
        ax.set_ylabel("运行时间（毫秒）", fontname=FONT_CHINESE)

        # 格式化坐标轴
        ax.grid(True, which="major", ls="--", color="gray", alpha=0.4, linewidth=1)
        ax.grid(True, which="minor", ls=":", color="gray", alpha=0.2, linewidth=0.8)
        sns.despine(ax=ax, offset=0, trim=False)

        save_plot(f"compare_time_vs_pop_D{dim}", "comparison")


def plot_comparison_time_vs_dim(df):
    target_pops = [50, 100, 200, 400, 800, 1600, 6400, 12800, 25600]
    available_pops = sorted(df["Population"].unique())
    target_pops = [p for p in target_pops if p in available_pops]

    for pop in target_pops:
        subset = df[df["Population"] == pop]
        plt.figure(figsize=(8, 6))

        ax = sns.lineplot(
            data=subset,
            x="Dimension",
            y="Time(ms)",
            hue="Algorithm",
            style="Algorithm",
            palette=ALGO_PALETTE,
            markers=ALGO_MARKERS,
            dashes=False,
            errorbar=("ci", 95),
            markersize=10,
            markeredgecolor="white",
            markeredgewidth=1.5,
            err_kws={"linewidth": 1.5},
            legend=False,  # 变更：移除图例
        )

        ax.set_yscale("log")
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        ax.set_xlabel("目标数", fontname=FONT_CHINESE)
        ax.set_ylabel("运行时间（毫秒）", fontname=FONT_CHINESE)

        # 格式化坐标轴
        ax.grid(True, which="major", ls="--", color="gray", alpha=0.4, linewidth=1)
        ax.grid(True, which="minor", ls=":", color="gray", alpha=0.2, linewidth=0.8)
        sns.despine(ax=ax, offset=0, trim=False)

        save_plot(f"compare_time_vs_dim_N{pop}", "comparison")


if __name__ == "__main__":
    set_academic_style()  # 应用样式
    print("Loading and merging data...")
    try:
        df = load_and_merge_data()
        print("Cleaning outliers...")
        df_clean = remove_outliers(
            df, "Time(ms)", ["Algorithm", "Dimension", "Population"]
        )

        print("Plotting...")
        plot_comparison_time_vs_pop(df_clean)
        plot_comparison_time_vs_dim(df_clean)
        print("Done! Plots saved to ./data/cuda/comparison_plots")

    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback

        traceback.print_exc()
