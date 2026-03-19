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
JSON_FILES = {
    "cuda_versions": "./data/cuda/benchmark_results.json",
}
OUTPUT_DIR = "./data/cuda/comparison_plots"
FONT_CHINESE = "SimSun"
FONT_ENGLISH = "Times New Roman"

def set_academic_style():
    """设置符合学术发表标准的绘图风格"""
    sns.set_style("ticks")
    # 配置跨族字体列表：英文用 Times New Roman，中文用 SimSun
    plt.rcParams["font.family"] = ["Times New Roman", "SimSun"]
    plt.rcParams["axes.unicode_minus"] = False

    # 线条与标记配置
    plt.rcParams["lines.linewidth"] = 2
    plt.rcParams["lines.markersize"] = 9
    plt.rcParams["lines.markeredgewidth"] = 1.5

    # 坐标轴配置
    plt.rcParams["axes.linewidth"] = 1.5
    plt.rcParams["xtick.major.width"] = 1.5
    plt.rcParams["ytick.major.width"] = 1.5
    plt.rcParams["xtick.direction"] = "in"
    plt.rcParams["ytick.direction"] = "in"

    # 字体大小
    plt.rcParams["axes.labelsize"] = 16
    plt.rcParams["xtick.labelsize"] = 14
    plt.rcParams["ytick.labelsize"] = 14
    
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

def load_rank_data():
    """加载并处理 Rank 数据"""
    all_records = []
    path = JSON_FILES["cuda_versions"]
    if not os.path.exists(path):
        print(f"Warning: File not found: {path}")
        return pd.DataFrame()

    with open(path, "r") as f:
        raw_data = json.load(f)

    for algo_name, dim_data in raw_data.items():
        for d_str, pop_data in dim_data.items():
            d = int(d_str)
            for n_str, metrics in pop_data.items():
                n = int(n_str)
                # 只从 benchmark_results.json 读取，该文件使用 all_max_ranks 列表
                ranks = metrics.get("all_max_ranks", [])
                for r in ranks:
                    all_records.append({
                        "Dimension": d,
                        "Population": n,
                        "MaxRank": r + 1  # 转换为 1-based 层数
                    })
    df = pd.DataFrame(all_records)
    return df

def save_plot(filename, subfolder):
    path = os.path.join(OUTPUT_DIR, subfolder)
    os.makedirs(path, exist_ok=True)
    full_path = os.path.join(path, filename)
    plt.savefig(full_path + ".svg", bbox_inches="tight", format="svg")
    print(f"Saved: {full_path}.svg")
    plt.close()

def plot_rank_vs_pop(df):
    """绘制 Max Rank 随种群规模的变化 (固定维度)"""
    target_dims = [2, 3, 5, 8, 10]
    subset = df[df["Dimension"].isin(target_dims)].copy()
    subset["Dimension"] = subset["Dimension"].astype(str)
    # 重命名列名，Seaborn 会自动将其作为图例标题
    subset = subset.rename(columns={"Dimension": "目标维度"})

    plt.figure(figsize=(8, 6))
    ax = sns.lineplot(data=subset, x="Population", y="MaxRank", hue="目标维度", 
                      style="目标维度", markers=True, dashes=False, palette="viridis",
                      errorbar=("ci", 95))
    
    ax.set_xscale("log")
    ax.set_xlabel("种群规模 ($N$)", fontname=FONT_CHINESE)
    ax.set_ylabel("最大非支配等级", fontname=FONT_CHINESE)
    ax.grid(True, which="both", ls="--", alpha=0.4)

    # 设置图例标题字体
    legend = ax.legend(title="目标维度")
    plt.setp(legend.get_title(), fontname=FONT_CHINESE)

    sns.despine()
    save_plot("rank_vs_pop_multi_dim", "rank_analysis")

def plot_rank_vs_dim(df):
    """绘制 Max Rank 随维度的变化 (固定种群规模)"""
    target_pops = [800, 1600, 6400, 25600, 102400]
    subset = df[df["Population"].isin(target_pops)].copy()
    subset["Population"] = subset["Population"].astype(str)
    # 重命名列名，Seaborn 会自动将其作为图例标题
    subset = subset.rename(columns={"Population": "种群规模"})

    plt.figure(figsize=(8, 6))
    ax = sns.lineplot(data=subset, x="Dimension", y="MaxRank", hue="种群规模", 
                      style="种群规模", markers=True, dashes=False, palette="magma",
                      errorbar=("ci", 95))
    
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    ax.set_xlabel("目标数", fontname=FONT_CHINESE)
    ax.set_ylabel("最大非支配等级", fontname=FONT_CHINESE)
    ax.grid(True, which="both", ls="--", alpha=0.4)

    # 设置图例标题字体，并确保内容字体为英文衬线体
    legend = ax.legend(title="种群规模")
    plt.setp(legend.get_title(), fontname=FONT_CHINESE)
    for text in legend.get_texts():
        text.set_fontname(FONT_ENGLISH)

    sns.despine()
    save_plot("rank_vs_dim_multi_pop", "rank_analysis")

if __name__ == "__main__":
    set_academic_style()
    df = load_rank_data()
    if not df.empty:
        plot_rank_vs_pop(df)
        plot_rank_vs_dim(df)
