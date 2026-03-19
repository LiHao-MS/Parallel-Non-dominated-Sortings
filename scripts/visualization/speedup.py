import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns

# ================= 配置区域 =================
# 输入文件路径
JSON_FILES = {
    "cuda_versions": "./data/cuda/benchmark_results.json",
    "other_baselines": "./data/cuda/nds_benchmark.json",
}
OUTPUT_DIR = "./data/cuda/comparison_plots"
FONT_CHINESE = "SimSun"
FONT_ENGLISH = "Times New Roman"

# -------------------------------------------------------
# 【关键设置】在此处切换 Baseline
# 选项: "evox_cuda" (对比同类GPU竞品) 或 "pymoo_cpu" (展示GPU加速红利)
BASELINE_KEY = "evox_cuda"
# -------------------------------------------------------

# 算法名称美化映射
ALGO_MAP = {
    "ndsort_bisplit": "BiSplit (Ours)",
    "ndsort_tilewise": "TileWise (Ours)",
    "evox_cuda": "EvoX (GPU)",
    "pymoo_cpu": "Pymoo (CPU)",
}

# 视觉风格定义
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


def set_academic_style():
    sns.set_style("ticks")
    # 配置跨族字体列表：英文用 Times New Roman，中文用 SimSun
    plt.rcParams["font.family"] = ["Times New Roman", "SimSun"]
    plt.rcParams["axes.unicode_minus"] = False

    # 线条更粗，标记更清晰
    plt.rcParams["lines.linewidth"] = 2.5
    plt.rcParams["lines.markersize"] = 9
    plt.rcParams["lines.markeredgewidth"] = 1.5
    plt.rcParams["axes.linewidth"] = 1.5
    plt.rcParams["xtick.major.width"] = 1.5
    plt.rcParams["ytick.major.width"] = 1.5
    plt.rcParams["axes.labelsize"] = 16
    plt.rcParams["xtick.labelsize"] = 14
    plt.rcParams["ytick.labelsize"] = 14


def load_data():
    """加载原始数据"""
    all_records = []
    for key, path in JSON_FILES.items():
        if not os.path.exists(path):
            continue
        with open(path, "r") as f:
            raw_data = json.load(f)
        for algo_name, dim_data in raw_data.items():
            # 这里保留原始 key (如 evox_cuda) 以便计算，最后再 map 名字
            for d_str, pop_data in dim_data.items():
                d = int(d_str)
                for n_str, metrics in pop_data.items():
                    n = int(n_str)
                    times = metrics.get("all_times", [])
                    for t in times:
                        all_records.append(
                            {
                                "algo_key": algo_name,
                                "Dimension": d,
                                "Population": n,
                                "Time": t,
                            }
                        )
    return pd.DataFrame(all_records)


def calculate_speedup(df, baseline_key):
    """计算相对于 baseline 的加速比"""
    # 1. 提取 Baseline 数据
    baseline_df = df[df["algo_key"] == baseline_key]
    if baseline_df.empty:
        raise ValueError(f"Baseline '{baseline_key}' not found in data!")

    # 建立查找表: (Dimension, Population) -> Baseline Mean Time (以均值为基准计算加速比分布)
    baseline_lookup = baseline_df.groupby(["Dimension", "Population"])["Time"].mean().to_dict()

    # 2. 计算 Speedup
    # Speedup = T_base / T_target
    speedup_records = []

    for idx, row in df.iterrows():
        d, n = row["Dimension"], row["Population"]
        t_target = row["Time"]
        key = (d, n)

        if key in baseline_lookup:
            t_base = baseline_lookup[key]
            speedup = t_base / t_target

            speedup_records.append(
                {
                    "Algorithm": ALGO_MAP.get(row["algo_key"], row["algo_key"]),
                    "Dimension": d,
                    "Population": n,
                    "Speedup": speedup,
                }
            )

    return pd.DataFrame(speedup_records)


def save_plot(filename, subfolder):
    path = os.path.join(OUTPUT_DIR, subfolder)
    os.makedirs(path, exist_ok=True)
    full_path = os.path.join(path, filename)
    plt.savefig(full_path + ".svg", bbox_inches="tight", format="svg")
    print(f"Saved: {full_path}.svg")
    plt.close()


def plot_speedup_vs_pop(df):
    target_dims = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    available_dims = sorted(df["Dimension"].unique())
    target_dims = [d for d in target_dims if d in available_dims]

    baseline_pretty_name = ALGO_MAP.get(BASELINE_KEY, BASELINE_KEY)

    for dim in target_dims:
        subset = df[df["Dimension"] == dim]
        plt.figure(figsize=(8, 6))

        ax = sns.lineplot(
            data=subset,
            x="Population",
            y="Speedup",
            hue="Algorithm",
            style="Algorithm",
            palette=ALGO_PALETTE,
            markers=ALGO_MARKERS,
            dashes=False,
            errorbar=("ci", 95),
            markersize=10,
            markeredgecolor="white",
            markeredgewidth=1.5,
            legend=False,
        )

        ax.set_xscale("log")
        # Y轴使用线性刻度 (Linear)，最能体现差距！
        # 如果 Baseline 是 Pymoo 且差距过大(比如10000倍)，可以考虑手动开启 log
        # ax.set_yscale("log")

        ax.set_xlabel("种群规模", fontname=FONT_CHINESE)
        ax.set_ylabel(
            "加速比",
            fontname=FONT_CHINESE,
        )

        # 添加一条 y=1 的基准线 (虚线)
        # ax.axhline(1, color="gray", linestyle="--", linewidth=1.5, alpha=0.7)

        # 格式化网格
        ax.grid(True, which="major", ls="--", color="gray", alpha=0.3)
        sns.despine(ax=ax, offset=0)

        save_plot(f"speedup_vs_pop_D{dim}_base_{BASELINE_KEY}", "speedup")


def plot_speedup_vs_dim(df):
    target_pops = [50, 100, 200, 400, 800, 1600, 6400, 12800, 25600]
    available_pops = sorted(df["Population"].unique())
    target_pops = [p for p in target_pops if p in available_pops]

    baseline_pretty_name = ALGO_MAP.get(BASELINE_KEY, BASELINE_KEY)

    for pop in target_pops:
        subset = df[df["Population"] == pop]
        plt.figure(figsize=(8, 6))

        ax = sns.lineplot(
            data=subset,
            x="Dimension",
            y="Speedup",
            hue="Algorithm",
            style="Algorithm",
            palette=ALGO_PALETTE,
            markers=ALGO_MARKERS,
            dashes=False,
            errorbar=("ci", 95),
            markersize=10,
            markeredgecolor="white",
            markeredgewidth=1.5,
            legend=False,
        )

        # Y轴线性刻度
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
        ax.set_xlabel("目标数", fontname=FONT_CHINESE)
        ax.set_ylabel(
            "加速比",
            fontname=FONT_CHINESE,
        )

        # ax.axhline(1, color="gray", linestyle="--", linewidth=1.5, alpha=0.7)
        ax.grid(True, which="major", ls="--", color="gray", alpha=0.3)
        sns.despine(ax=ax, offset=0)

        save_plot(f"speedup_vs_dim_N{pop}_base_{BASELINE_KEY}", "speedup")


if __name__ == "__main__":
    set_academic_style()
    print(f"Loading data and calculating speedup (Baseline: {BASELINE_KEY})...")

    df_raw = load_data()
    if not df_raw.empty:
        try:
            df_speedup = calculate_speedup(df_raw, BASELINE_KEY)
            print(f"Calculated speedup records. Plotting...")

            plot_speedup_vs_pop(df_speedup)
            plot_speedup_vs_dim(df_speedup)
            print("Done!")
        except ValueError as e:
            print(f"Error: {e}")
            print(f"Available keys in data: {df_raw['algo_key'].unique()}")
    else:
        print("No data found.")
