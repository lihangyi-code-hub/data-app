import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from io import BytesIO
import json
import re
import numpy as np
from shapely.geometry import shape

# 尝试使用投影坐标计算真实面积（km²）；若环境缺少 pyproj，则退化为经纬度面积代理
try:
    from shapely.ops import transform
    import pyproj
    _HAS_PYPROJ = True
except Exception:
    _HAS_PYPROJ = False

# 朝阳区街道与地区关键词
CHAOYANG_STREETS = [
    "朝外", "劲松", "建外", "呼家楼", "八里庄", "三里屯", "团结湖", "双井",
    "垡头", "左家庄", "小关", "和平街", "酒仙桥", "首都机场", "潘家园",
    "六里屯", "麦子店", "香河园", "亚运村", "望京", "安贞", "大屯",
    "奥运村", "东湖"
]

CHAOYANG_AREAS = [
    "太阳宫", "小红门", "常营", "管庄", "孙河", "东坝", "王四营", "崔各庄",
    "豆各庄", "来广营", "将台", "高碑店", "十八里店", "东风", "黑庄户",
    "金盏", "平房", "南磨房", "三间房"
]


CHAOYANG_KEYWORDS = CHAOYANG_STREETS + CHAOYANG_AREAS
# 内置地图文件路径（无需用户上传）
DEFAULT_GEOJSON_PATH = "朝阳区 (1).geojson"


def norm_street(s: str) -> str:
    """统一呼叫数据与 geojson 中的街道命名"""
    if s is None:
        return ""
    s = str(s).strip()
    s = s.replace("　", " ").replace("（", "(").replace("）", ")")
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"\(.*?\)", "", s)
    s = re.sub(r"(街道办事处|地区办事处|办事处)$", "", s)
    s = re.sub(r"(街道|地区|乡|镇|开发区|管委会)$", "", s)
    s = re.sub(r"^(北京市)?(朝阳区)?", "", s)
    return s


def geom_area_km2(geom):
    """计算几何面积(km²)。优先投影到 EPSG:3857 计算 m²，再换算；否则用度²代理。"""
    if geom is None:
        return np.nan
    try:
        if _HAS_PYPROJ:
            project = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True).transform
            g2 = transform(project, geom)
            return float(g2.area) / 1e6
        return float(geom.area)
    except Exception:
        return np.nan


def draw_heatmap_streamlit(
    plot_df,
    value_col,
    title,
    vmin,
    vmax,
    show_labels=True,
    label_col="街道",
    label_fontsize=7,
    cmap_name="OrRd",
):
    fig, ax = plt.subplots(figsize=(8, 9))
    labeled = set()

    for _, row in plot_df.iterrows():
        geom = row["geometry"]
        val = row[value_col]

        if pd.isna(val):
            color = (0.92, 0.92, 0.92, 1.0)
        else:
            t = 0 if vmax == vmin else (float(val) - float(vmin)) / (float(vmax) - float(vmin))
            t = max(0.0, min(1.0, float(t)))
            color = getattr(plt.cm, cmap_name)(t)

        geoms = [geom] if geom.geom_type == "Polygon" else geom.geoms
        for g in geoms:
            x, y = g.exterior.xy
            ax.fill(x, y, facecolor=color, edgecolor="white", linewidth=0.6)

        if show_labels and label_col in plot_df.columns:
            name = row.get(label_col, "")
            if isinstance(name, str) and name.strip() and name not in labeled:
                try:
                    c = geom.representative_point()
                    simple_name = name
                    for suf in ["街道", "地区", "乡", "镇"]:
                        if simple_name.endswith(suf):
                            simple_name = simple_name[:-len(suf)]
                    ax.text(
                        c.x, c.y, simple_name,
                        ha="center", va="center",
                        fontsize=label_fontsize,
                        color="black",
                        alpha=0.9
                    )
                    labeled.add(name)
                except Exception:
                    pass

    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title)

    sm = plt.cm.ScalarMappable(cmap=cmap_name, norm=plt.Normalize(vmin=vmin, vmax=vmax))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label(value_col)
    return fig

plt.rcParams["font.sans-serif"] = ["Arial Unicode MS"]  # Mac 常用中文字体
plt.rcParams["axes.unicode_minus"] = False

st.set_page_config(page_title="急救数据可视化平台", layout="wide")

st.title("急救数据可视化平台")
st.write("上传 Excel 或 CSV 文件，进行任务量与趋势分析。")

uploaded_file = st.file_uploader("上传数据文件", type=["xlsx", "csv"])

# 兼容旧版 Streamlit（没有 cache_data 时使用 cache）
try:
    cache_decorator = st.cache_data
except AttributeError:
    cache_decorator = st.cache

@cache_decorator
def load_data(file_name, file_bytes):
    if file_name.endswith(".xlsx"):
        return pd.read_excel(BytesIO(file_bytes))

    # 兼容 UTF-8 / GBK / ANSI 等常见 CSV 编码
    for encoding in ["utf-8", "utf-8-sig", "gbk", "gb18030"]:
        try:
            return pd.read_csv(BytesIO(file_bytes), encoding=encoding)
        except Exception:
            continue

    # 最后兜底，交给 pandas 自动尝试
    return pd.read_csv(BytesIO(file_bytes))

if uploaded_file is not None:
    st.success(f"已上传文件：{uploaded_file.name}")
    st.write(f"文件大小：{uploaded_file.size:,} bytes")

    try:
        file_bytes = uploaded_file.getvalue()
        df = load_data(uploaded_file.name, file_bytes)
    except Exception as e:
        st.error("文件读取失败，请检查文件格式、编码或依赖是否安装完整。")
        st.exception(e)
        st.stop()

    if df is None or df.empty:
        st.warning("文件已读取，但没有数据。请检查表格内容是否为空。")
        st.stop()

    # 删除完全重复的行
    original_len = len(df)
    df = df.drop_duplicates().copy()
    removed_duplicates = original_len - len(df)
    if removed_duplicates > 0:
        st.info(f"已删除完全重复的记录：{removed_duplicates:,} 行")

    st.subheader("原始数据预览")
    st.write(f"数据维度：{df.shape[0]} 行 × {df.shape[1]} 列")
    st.write("字段名：", list(df.columns))
    st.dataframe(df.head())

    # 时间列处理
    time_col = "调度震铃时刻"
    backup_time_col = "首次来电受理时刻"

    if time_col in df.columns:
        df[time_col] = pd.to_datetime(df[time_col], errors="coerce")

        # 如果“调度震铃时刻”为空，则用“首次来电受理时刻”补充
        if backup_time_col in df.columns:
            df[backup_time_col] = pd.to_datetime(df[backup_time_col], errors="coerce")
            df[time_col] = df[time_col].fillna(df[backup_time_col])

        # 删除仍然没有时间的数据
        df = df[df[time_col].notna()].copy()

        df["month"] = df[time_col].dt.to_period("M").astype(str)
        df["date"] = df[time_col].dt.date

    else:
        st.warning(f"未找到时间列：{time_col}，月度趋势图将无法生成。")

    # 基于“街道”列标记任务区域（朝阳区任务 / 其他区）
    if "街道" in df.columns:
        df["街道"] = df["街道"].astype(str).str.strip()
        df["街道_key"] = df["街道"].apply(norm_street)
        pattern = "|".join(CHAOYANG_KEYWORDS)
        df["任务区域"] = df["街道"].str.contains(pattern, na=False).map(
            {True: "朝阳区任务", False: "其他区"}
        )
    else:
        st.warning("未找到“街道”列，无法进行区域内外任务标记。")

    # 侧边栏筛选
    st.sidebar.header("筛选条件")
    if "分中心" in df.columns:
        centers = ["全部"] + sorted(df["分中心"].dropna().astype(str).unique().tolist())
        selected_center = st.sidebar.selectbox("分中心", centers)
        if selected_center != "全部":
            df = df[df["分中心"].astype(str) == selected_center]

    if "出车分站" in df.columns:
        stations = ["全部"] + sorted(df["出车分站"].dropna().astype(str).unique().tolist())
        selected_station = st.sidebar.selectbox("出车分站", stations)
        if selected_station != "全部":
            df = df[df["出车分站"].astype(str) == selected_station]

    if "街道" in df.columns:
        streets = ["全部"] + sorted(df["街道"].dropna().astype(str).unique().tolist())
        selected_street = st.sidebar.selectbox("街道", streets)
        if selected_street != "全部":
            df = df[df["街道"].astype(str) == selected_street]

    # 侧边栏：功能标签选择（先选类别，再选类别下功能）
    # - 通用类：核心指标
    # - 空间类：街道分析、地址类别分布
    # - 时间类：月度任务量趋势、最忙滚动窗口
    # - 支援类：区域内外分析
    st.sidebar.header("功能选择")
    st.sidebar.markdown("**先选择类别，再选择对应功能**")

    selected_categories = []
    if st.sidebar.checkbox("通用类", value=True, key="cat_general"):
        selected_categories.append("通用类")
    if st.sidebar.checkbox("时间类", value=True, key="cat_temporal"):
        selected_categories.append("时间类")
    if st.sidebar.checkbox("空间类", value=True, key="cat_spatial"):
        selected_categories.append("空间类")
    if st.sidebar.checkbox("支援类", value=True, key="cat_support"):
        selected_categories.append("支援类")

    general_modules = []
    spatial_modules = []
    temporal_modules = []
    support_modules = []

    if "通用类" in selected_categories:
        st.sidebar.markdown("**通用类功能**")
        general_modules = st.sidebar.multiselect(
            "选择通用类功能",
            ["数据情况"],
            default=["数据情况"],
            key="general_modules"
        )

    if "时间类" in selected_categories:
        st.sidebar.markdown("**时间类功能**")
        temporal_modules = st.sidebar.multiselect(
            "选择时间类功能",
            ["整体趋势" ,"同时段对比" ,"最忙滚动窗口", "每日需求结构"],
            default=["整体趋势" ,"同时段对比", "最忙滚动窗口", "每日需求结构"],
            key="temporal_modules"
        )

    if "空间类" in selected_categories:
        st.sidebar.markdown("**空间类功能**")
        spatial_modules = st.sidebar.multiselect(
            "选择空间类功能",
            ["街道分析", "地址类别分布"],
            default=["街道分析", "地址类别分布"],
            key="spatial_modules"
        )


    if "支援类" in selected_categories:
        st.sidebar.markdown("**支援类功能**")
        support_modules = st.sidebar.multiselect(
            "选择支援类功能",
            ["区域内外分析", "外部支援"],
            default=["区域内外分析", "外部支援"],
            key="support_modules"
        )

    selected_modules = general_modules + spatial_modules + temporal_modules + support_modules


    st.subheader("筛选后数据量")
    st.write(f"当前记录数：{len(df):,}")

    # 反应时间
    mean_rt = None
    if "出车时刻" in df.columns and "到达时刻" in df.columns:
        df["出车时刻"] = pd.to_datetime(df["出车时刻"], errors="coerce")
        df["到达时刻"] = pd.to_datetime(df["到达时刻"], errors="coerce")
        df["反应时间_分钟"] = (df["到达时刻"] - df["出车时刻"]).dt.total_seconds() / 60
        mean_rt = df["反应时间_分钟"].dropna().mean()

    # 日均任务量
    daily_avg = None
    if "date" in df.columns:
        daily_calls = df.groupby("date").size()
        if len(daily_calls) > 0:
            daily_avg = daily_calls.mean()

    st.markdown("---")
    # =========================
    # 功能标签：数据情况
    # 模块：总任务数 / 日均任务量 / 平均反应时间 / 总体趋势图片
    # =========================
    if "数据情况" in selected_modules:
        # 指标卡
        c1, c2, c3 = st.columns(3)
        c1.metric("总任务数", f"{len(df):,}")
        c2.metric("日均任务量", f"{daily_avg:.2f}" if daily_avg is not None else "无")
        c3.metric("平均反应时间(分钟)", f"{mean_rt:.2f}" if mean_rt is not None else "无")

        st.markdown("---")
    # =========================
    # 功能标签：时间类
    # 模块：整体趋势
    # =========================
    if "整体趋势" in selected_modules and "month" in df.columns:
        st.subheader("整体趋势")
        monthly_calls = df.groupby("month").size().sort_index()

        # 总体趋势图片
        if "date" in df.columns:
            overall_daily = df.groupby("date").size().sort_index()
            if not overall_daily.empty:
                st.subheader("1.总体趋势图片")
                fig_overall, ax_overall = plt.subplots(figsize=(12, 4))
                ax_overall.plot(overall_daily.index, overall_daily.values, linewidth=1.5)
                ax_overall.set_title("总体任务量趋势")
                ax_overall.set_xlabel("日期")
                ax_overall.set_ylabel("任务量")
                plt.xticks(rotation=45)
                st.pyplot(fig_overall)

                peak_date = overall_daily.idxmax()
                peak_value = int(overall_daily.max())
                trough_date = overall_daily.idxmin()
                trough_value = int(overall_daily.min())
                mean_value = float(overall_daily.mean())
                std_value = float(overall_daily.std()) if len(overall_daily) > 1 else 0.0
                cv_value = std_value / mean_value if mean_value > 0 else np.nan

                rolling_mean_7 = overall_daily.rolling(7, min_periods=1).mean()
                trend_delta = float(rolling_mean_7.iloc[-1] - rolling_mean_7.iloc[0]) if len(
                    rolling_mean_7) > 1 else 0.0
                trend_ratio = trend_delta / mean_value if mean_value > 0 else 0.0

                if trend_ratio >= 0.05:
                    trend_text = "上升"
                elif trend_ratio <= -0.05:
                    trend_text = "下降"
                else:
                    trend_text = "平稳"

                if pd.isna(cv_value):
                    volatility_text = "无法判断"
                elif cv_value >= 0.30:
                    volatility_text = "波动较大"
                elif cv_value >= 0.15:
                    volatility_text = "波动中等"
                else:
                    volatility_text = "波动较小"

                st.markdown("**分析结论**")
                st.write("**整体特征**")
                st.write(f"1. 整体趋势判断：**{trend_text}**。")
                st.write(f"2. 峰值日期：{peak_date}，任务量 {peak_value}；谷值日期：{trough_date}，任务量 {trough_value}。")
                st.write(f"3. 全期日均任务量约为 {mean_value:.1f}。")

                st.write("**波动特征**")
                st.write(f"1. 波动程度判断：**{volatility_text}**。")
                st.write(f"2. 日度标准差约为 {std_value:.1f}，变异系数约为 {cv_value:.2f}。" if pd.notna(cv_value) else f"5. 日度标准差约为 {std_value:.1f}，当前样本不足以稳定评估变异系数。")


        if monthly_calls.empty:
            st.info("当前筛选条件下没有月度数据。")
        else:
            st.subheader("2.月度趋势图片")
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(monthly_calls.index, monthly_calls.values, marker="o")
            ax.set_xlabel("月份")
            ax.set_ylabel("任务量")
            ax.set_title("月度任务量趋势")
            plt.xticks(rotation=45)
            st.pyplot(fig)

            peak_month = monthly_calls.idxmax()
            peak_value = int(monthly_calls.max())
            low_month = monthly_calls.idxmin()
            low_value = int(monthly_calls.min())

            monthly_growth = monthly_calls.pct_change()
            valid_growth = monthly_growth.dropna()

            if len(monthly_calls) >= 2:
                first_month_value = float(monthly_calls.iloc[0])
                last_month_value = float(monthly_calls.iloc[-1])
                total_change_ratio = (last_month_value - first_month_value) / first_month_value if first_month_value > 0 else 0
            else:
                total_change_ratio = 0

            if valid_growth.empty:
                trend_text = "无法判断"
                stability_text = "无法判断"
                avg_growth_text = "无"
            else:
                avg_growth = float(valid_growth.mean())
                growth_std = float(valid_growth.std()) if len(valid_growth) > 1 else 0.0

                if total_change_ratio >= 0.10:
                    trend_text = "上升趋势"
                elif total_change_ratio <= -0.10:
                    trend_text = "下降趋势"
                else:
                    trend_text = "总体平稳"

                if growth_std <= 0.05:
                    stability_text = "波动较小，需求较稳定"
                elif growth_std <= 0.15:
                    stability_text = "波动中等，需求基本稳定"
                else:
                    stability_text = "波动较大，需求不够稳定"

                avg_growth_text = f"{avg_growth:.1%}"

            st.markdown("**分析结论**")
            st.write(f"1. 最高月份：{peak_month}，任务量 {peak_value}。")
            st.write(f"2. 最低月份：{low_month}，任务量 {low_value}。")
            st.write(f"3. 月度需求判断：**{trend_text}**。")
            st.write(f"4. 月度需求稳定性：**{stability_text}**。")
            st.write(f"5. 平均月度环比增长率：{avg_growth_text}。")

        st.markdown("---")

    # =========================
    # 功能标签：时间类
    # 模块：同时段对比
    # =========================
    if "同时段对比" in selected_modules and time_col in df.columns:
        st.subheader("同时段对比")

        df_compare = df.copy()
        df_compare[time_col] = pd.to_datetime(df_compare[time_col], errors="coerce")
        df_compare = df_compare[df_compare[time_col].notna()].copy()

        if df_compare.empty:
            st.info("当前筛选条件下没有可用于同时段对比的数据。")
        else:
            df_compare["year"] = df_compare[time_col].dt.year.astype(str)
            df_compare["month_num"] = df_compare[time_col].dt.month
            df_compare["day"] = df_compare[time_col].dt.day
            df_compare["hour"] = df_compare[time_col].dt.hour

            compare_mode = st.radio(
                "选择对比粒度",
                ["按月对比", "按日内小时对比"],
                horizontal=True,
                key="same_period_compare_mode"
            )

            available_years = sorted(df_compare["year"].dropna().unique().tolist())
            if len(available_years) < 2:
                st.info("当前数据中年份不足 2 个，无法进行跨年同时段对比。")
            else:
                selected_years = st.multiselect(
                    "选择需要对比的年份",
                    available_years,
                    default=available_years,
                    key="same_period_compare_years"
                )

                if len(selected_years) < 2:
                    st.info("请至少选择 2 个年份进行对比。")
                else:
                    df_compare = df_compare[df_compare["year"].isin(selected_years)].copy()

                    if compare_mode == "按月对比":
                        compare_df = (
                            df_compare.groupby(["month_num", "year"])
                            .size()
                            .unstack(fill_value=0)
                            .sort_index()
                        )

                        if compare_df.empty:
                            st.info("当前筛选条件下没有按月对比数据。")
                        else:
                            fig_cmp, ax_cmp = plt.subplots(figsize=(10, 5))
                            for col in compare_df.columns:
                                ax_cmp.plot(compare_df.index, compare_df[col], marker="o", label=str(col))
                            ax_cmp.set_xlabel("月份")
                            ax_cmp.set_ylabel("任务量")
                            ax_cmp.set_title("不同年份相同月份任务量对比")
                            ax_cmp.set_xticks(range(1, 13))
                            ax_cmp.legend(title="年份")
                            ax_cmp.grid(True, linestyle="--", alpha=0.3)
                            st.pyplot(fig_cmp)

                            st.markdown("**分析结论**")
                            max_year = compare_df.sum(axis=0).idxmax()
                            min_year = compare_df.sum(axis=0).idxmin()
                            st.write(f"1. 在所选年份中，总任务量最高的是 {max_year} 年，最低的是 {min_year} 年。")

                            peak_months = {}
                            for col in compare_df.columns:
                                if compare_df[col].sum() > 0:
                                    peak_months[col] = int(compare_df[col].idxmax())
                            if peak_months:
                                peak_summary = pd.Series(list(peak_months.values())).value_counts().sort_index()
                                common_peak_month = int(peak_summary.idxmax())
                                common_peak_count = int(peak_summary.max())
                                st.write(f"2. 共同高峰月份主要集中在 {common_peak_month} 月（共 {common_peak_count} 个年份达到峰值）。")
                            else:
                                st.write("2. 当前无法识别共同高峰月份。")

                            yoy_growth = {}
                            sorted_cols = sorted(compare_df.columns.tolist())
                            for prev_year, curr_year in zip(sorted_cols[:-1], sorted_cols[1:]):
                                prev_total = compare_df[prev_year].sum()
                                curr_total = compare_df[curr_year].sum()
                                if prev_total > 0:
                                    yoy_growth[f"{prev_year}->{curr_year}"] = (curr_total - prev_total) / prev_total
                            if yoy_growth:
                                yoy_text = "，".join([f"{k}: {v:.1%}" for k, v in yoy_growth.items()])
                                st.write(f"3. 年度同时段总量变化：{yoy_text}。")
                            else:
                                st.write("3. 当前无法稳定计算跨年总量变化。")

                    else:
                        selected_month = st.selectbox(
                            "选择用于跨年日内对比的月份",
                            list(range(1, 13)),
                            index=0,
                            key="same_period_compare_selected_month"
                        )

                        df_hour_compare = df_compare[df_compare["month_num"] == selected_month].copy()
                        compare_df = (
                            df_hour_compare.groupby(["hour", "year"])
                            .size()
                            .unstack(fill_value=0)
                            .reindex(range(24), fill_value=0)
                        )

                        if compare_df.empty:
                            st.info("当前筛选条件下没有按日内小时对比数据。")
                        else:
                            fig_cmp, ax_cmp = plt.subplots(figsize=(10, 5))
                            for col in compare_df.columns:
                                ax_cmp.plot(compare_df.index, compare_df[col], marker="o", label=str(col))
                            ax_cmp.set_xlabel("小时")
                            ax_cmp.set_ylabel("任务量")
                            ax_cmp.set_title(f"不同年份 {selected_month} 月日内呼叫结构对比")
                            ax_cmp.set_xticks(range(0, 24))
                            ax_cmp.legend(title="年份")
                            ax_cmp.grid(True, linestyle="--", alpha=0.3)
                            st.pyplot(fig_cmp)

                            st.markdown("**分析结论**")
                            peak_hours = {}
                            for col in compare_df.columns:
                                if compare_df[col].sum() > 0:
                                    peak_hours[col] = int(compare_df[col].idxmax())

                            if peak_hours:
                                hour_summary = pd.Series(list(peak_hours.values())).value_counts().sort_index()
                                common_peak_hour = int(hour_summary.idxmax())
                                common_peak_count = int(hour_summary.max())
                                st.write(f"1. {selected_month} 月跨年日内高峰主要集中在 {common_peak_hour} 点（共 {common_peak_count} 个年份达到峰值）。")
                                for year, hour in peak_hours.items():
                                    st.write(f"- {year} 年峰值小时：{hour} 点。")
                            else:
                                st.write(f"1. 当前无法识别 {selected_month} 月的跨年日内高峰时点。")

                            total_by_year = compare_df.sum(axis=0)
                            if not total_by_year.empty:
                                max_year = total_by_year.idxmax()
                                min_year = total_by_year.idxmin()
                                st.write(f"2. 在所选年份中，{selected_month} 月总任务量最高的是 {max_year} 年，最低的是 {min_year} 年。")
                            else:
                                st.write(f"2. 当前无法判断 {selected_month} 月跨年总量高低。")

        st.markdown("---")

    # =========================
    # 功能标签：最忙滚动窗口
    # 模块：代表性高峰窗口 / 滚动平均趋势 / 重点窗口标注图 / 月日热力图 / 月度总呼叫量对比
    # =========================
    if "最忙滚动窗口" in selected_modules and time_col in df.columns:
        st.subheader("最忙滚动窗口")

        busy_window = st.selectbox(
            "选择滚动窗口周期（天）",
            [8, 12, 16, 20, 24, 28],
            index=5,
            key="busy_window"
        )
        top_n_windows = st.slider(
            "显示前几个代表性高峰窗口",
            min_value=1,
            max_value=10,
            value=5,
            step=1,
            key="top_n_windows"
        )
        fill_missing_dates = st.checkbox(
            "补齐缺失日期为0",
            value=True,
            key="fill_missing_dates"
        )

        daily_busy = (
            df.groupby("date")
              .size()
              .reset_index(name="calls")
              .sort_values("date")
              .reset_index(drop=True)
        )

        if fill_missing_dates and not daily_busy.empty:
            full_dates = pd.date_range(daily_busy["date"].min(), daily_busy["date"].max(), freq="D")
            daily_busy = (
                daily_busy.set_index("date")
                         .reindex(full_dates, fill_value=0)
                         .rename_axis("date")
                         .reset_index()
            )

        if daily_busy.empty:
            st.info("当前筛选条件下没有可用于滚动窗口分析的日期数据。")
        else:
            daily_busy["month"] = daily_busy["date"].dt.to_period("M").astype(str)
            daily_busy["month_num"] = daily_busy["date"].dt.month
            daily_busy["day"] = daily_busy["date"].dt.day

            daily_busy[f"roll_{busy_window}_sum"] = daily_busy["calls"].rolling(window=busy_window, min_periods=busy_window).sum()
            daily_busy[f"roll_{busy_window}_avg"] = daily_busy["calls"].rolling(window=busy_window, min_periods=busy_window).mean()
            daily_busy["window_start"] = daily_busy["date"] - pd.Timedelta(days=busy_window - 1)
            daily_busy["window_end"] = daily_busy["date"]

            window_valid = daily_busy.dropna(subset=[f"roll_{busy_window}_sum"]).copy()
            window_valid = window_valid.sort_values(f"roll_{busy_window}_sum", ascending=False).reset_index(drop=True)

            selected_rows = []
            used_ranges = []
            for _, row in window_valid.iterrows():
                start = row["window_start"]
                end = row["window_end"]
                overlap = False

                if not overlap:
                    selected_rows.append(row)
                    used_ranges.append((start, end))
                if len(selected_rows) >= top_n_windows:
                    break

            main_top = pd.DataFrame(selected_rows)

            roll_avg_mean = daily_busy[f"roll_{busy_window}_avg"].mean(skipna=True)
            roll_avg_std = daily_busy[f"roll_{busy_window}_avg"].std(skipna=True)
            high_threshold = roll_avg_mean + 0.5 * roll_avg_std

            c_busy_1, c_busy_2, c_busy_3 = st.columns(3)
            c_busy_1.metric("滚动窗口长度", f"{busy_window}天")
            c_busy_2.metric("高需求阈值", f"{high_threshold:.2f}")
            c_busy_3.metric("代表性高峰窗口数", f"{len(main_top)}")

            st.markdown("**代表性高峰窗口**")
            if main_top.empty:
                st.info("当前筛选条件下没有识别到代表性高峰窗口。")
            else:
                main_top_display = main_top[["window_start", "window_end", f"roll_{busy_window}_sum", f"roll_{busy_window}_avg"]].copy()
                main_top_display = main_top_display.rename(columns={
                    f"roll_{busy_window}_sum": "窗口总呼叫量",
                    f"roll_{busy_window}_avg": "窗口平均日呼叫量",
                    "window_start": "窗口开始",
                    "window_end": "窗口结束",
                })
                st.dataframe(main_top_display)

            st.markdown("**每日呼叫量 + 滚动平均趋势**")
            fig_busy_1, ax_busy_1 = plt.subplots(figsize=(14, 5))
            ax_busy_1.plot(daily_busy["date"], daily_busy["calls"], alpha=0.35, label="每日呼叫量")
            ax_busy_1.plot(daily_busy["date"], daily_busy[f"roll_{busy_window}_avg"], linewidth=2.5, label=f"{busy_window}天滚动平均")
            ax_busy_1.axhline(high_threshold, linestyle="--", label="高需求阈值")
            ax_busy_1.set_title(f"急救需求趋势（{busy_window}天窗口）")
            ax_busy_1.set_xlabel("日期")
            ax_busy_1.set_ylabel("呼叫量")
            ax_busy_1.legend()
            plt.xticks(rotation=45)
            st.pyplot(fig_busy_1)

            st.markdown("**重点高需求窗口标注图**")
            fig_busy_2, ax_busy_2 = plt.subplots(figsize=(14, 5))
            ax_busy_2.plot(daily_busy["date"], daily_busy[f"roll_{busy_window}_avg"], linewidth=2.5, label=f"{busy_window}天滚动平均")
            ax_busy_2.axhline(high_threshold, linestyle="--", label="高需求阈值")

            if not main_top.empty:
                for _, row in main_top.iterrows():
                    ws = row["window_start"]
                    we = row["window_end"]
                    ax_busy_2.axvspan(ws, we, alpha=0.18)
                    mid = ws + (we - ws) / 2
                    ax_busy_2.text(
                        mid,
                        row[f"roll_{busy_window}_avg"],
                        f"{ws.strftime('%m-%d')}~{we.strftime('%m-%d')}",
                        ha="center",
                        va="bottom",
                        fontsize=9,
                    )

            ax_busy_2.set_title(f"{busy_window}天重点高需求窗口识别")
            ax_busy_2.set_xlabel("日期")
            ax_busy_2.set_ylabel(f"{busy_window}天平均日呼叫量")
            ax_busy_2.legend()
            plt.xticks(rotation=45)
            st.pyplot(fig_busy_2)

        st.markdown("---")

    # =========================
    # 功能标签：时间类
    # 模块：每日需求结构
    # =========================
    if "每日需求结构" in selected_modules and "month" in df.columns and time_col in df.columns:
        st.subheader("每日需求结构")

        # 生成小时字段
        df_hour = df.copy()
        df_hour["hour"] = pd.to_datetime(df_hour[time_col], errors="coerce").dt.hour

        hourly_month = (
            df_hour.groupby(["month", "hour"])
                   .size()
                   .reset_index(name="calls")
        )

        if hourly_month.empty:
            st.info("当前筛选条件下没有日内需求结构数据。")
        else:
            fig_struct, ax_struct = plt.subplots(figsize=(10, 5))

            peak_hours = {}
            for m in sorted(hourly_month["month"].unique()):
                sub = hourly_month[hourly_month["month"] == m]
                ax_struct.plot(sub["hour"], sub["calls"], marker="o", label=str(m))
                if not sub.empty:
                    peak_hours[str(m)] = int(sub.loc[sub["calls"].idxmax(), "hour"])

            ax_struct.set_xlabel("小时")
            ax_struct.set_ylabel("呼叫量")
            ax_struct.set_title("不同月份日内呼叫结构")
            ax_struct.set_xticks(range(0, 24))
            ax_struct.legend(title="月份", bbox_to_anchor=(1.02, 1), loc="upper left")
            ax_struct.grid(True, linestyle="--", alpha=0.3)

            st.pyplot(fig_struct)

            st.markdown("**分析结论**")
            st.write("1. 该图用于比较不同月份的日内高峰出现时点。")

            if peak_hours:
                peak_hour_series = pd.Series(list(peak_hours.values()))
                peak_hour_counts = peak_hour_series.value_counts().sort_index()
                major_peak_hours = peak_hour_counts[peak_hour_counts > 5]

                if not major_peak_hours.empty:
                    st.write("2. 主要峰值点（超过5个月份出现相同峰值小时）：")
                    for hour, cnt in major_peak_hours.items():
                        st.write(f"- {int(hour)} 点：共 {int(cnt)} 个月份达到峰值。")
                else:
                    st.write("2. 未发现超过5个月份共享的主要峰值点。")
            else:
                st.write("2. 当前筛选条件下无法识别主要峰值点。")

        st.markdown("---")

    # =========================
    # 功能标签：街道分析
    # 模块：街道任务量前10
    # =========================
    if "街道分析" in selected_modules and "街道" in df.columns:
        st.subheader("街道任务量前10")
        top_streets = df["街道"].value_counts().head(10)

        if top_streets.empty:
            st.info("当前筛选条件下没有街道数据。")
        else:
            fig2, ax2 = plt.subplots(figsize=(10, 5))
            ax2.bar(top_streets.index, top_streets.values)
            ax2.set_xlabel("街道")
            ax2.set_ylabel("任务量")
            ax2.set_title("街道任务量前10")
            plt.xticks(rotation=45)
            st.pyplot(fig2)

            st.markdown("**分析结论**")
            top_items = top_streets.head(3)
            for street, value in top_items.items():
                st.write(f"- {street}：{int(value)} 次。")

        st.markdown("---")

    # =========================
    # 功能标签：街道分析
    # 模块：街道热力图（使用内置 GeoJSON）
    # =========================
    if "街道分析" in selected_modules and "街道_key" in df.columns:
        st.subheader("街道热力图")
        st.caption(f"当前使用内置地图文件：{DEFAULT_GEOJSON_PATH}")

        try:
            with open(DEFAULT_GEOJSON_PATH, "r", encoding="utf-8") as f:
                gj = json.load(f)
        except Exception as e:
            st.error(f"内置 GeoJSON 读取失败：{DEFAULT_GEOJSON_PATH}")
            st.exception(e)
            st.stop()

        geo_records = []
        for ft in gj.get("features", []):
            props = ft.get("properties", {}) or {}
            name = props.get("name") or props.get("NAME") or props.get("Name")
            geom = ft.get("geometry")
            if not name or geom is None:
                continue
            try:
                geo_records.append({
                    "街道": str(name),
                    "街道_key": norm_street(name),
                    "geometry": shape(geom)
                })
            except Exception:
                continue

        geo_df = pd.DataFrame(geo_records)
        if geo_df.empty:
            st.warning("GeoJSON 中未解析出有效街道边界。")
        else:
            geo_df["面积_km2"] = geo_df["geometry"].apply(geom_area_km2)
            if not _HAS_PYPROJ:
                st.info("当前环境未检测到 pyproj，面积采用经纬度代理，仅适合做相对比较。")

            geo_keys = set(geo_df["街道_key"].unique())
            df_valid = df[df["街道_key"].isin(geo_keys)].copy()

            st.write(f"成功匹配到街道边界的记录数：{len(df_valid):,}")
            st.write(f"GeoJSON 街道数量：{len(geo_keys)}")

            if df_valid.empty:
                st.warning("当前筛选条件下没有匹配到 GeoJSON 街道边界的数据。")
            else:
                metric_option = st.radio(
                    "选择热力图指标",
                    ["总呼叫量", "呼叫密度"],
                    horizontal=True
                )

                month_options = ["汇总"]
                if "month" in df_valid.columns:
                    month_options += sorted(df_valid["month"].dropna().astype(str).unique().tolist())
                selected_month = st.selectbox("选择月份", month_options)

                if selected_month == "汇总":
                    agg_calls = df_valid.groupby("街道_key").size().reset_index(name="总呼叫量")
                    plot_df = geo_df.merge(agg_calls, on="街道_key", how="left")
                    plot_df["呼叫密度"] = plot_df["总呼叫量"] / plot_df["面积_km2"]
                    title_suffix = "汇总"
                else:
                    df_month = df_valid[df_valid["month"].astype(str) == selected_month].copy()
                    agg_calls = df_month.groupby("街道_key").size().reset_index(name="总呼叫量")
                    plot_df = geo_df.merge(agg_calls, on="街道_key", how="left")
                    plot_df["呼叫密度"] = plot_df["总呼叫量"] / plot_df["面积_km2"]
                    title_suffix = f"{selected_month}"

                values = plot_df[metric_option].to_numpy(dtype=float)
                finite_values = values[np.isfinite(values)]
                vmin = 0.0
                if finite_values.size == 0:
                    vmax = 1.0
                else:
                    if metric_option == "呼叫密度":
                        vmax = float(np.nanpercentile(finite_values, 95))
                        if vmax <= 0:
                            vmax = float(np.nanmax(finite_values)) if np.nanmax(finite_values) > 0 else 1.0
                    else:
                        vmax = float(np.nanmax(finite_values)) if np.nanmax(finite_values) > 0 else 1.0

                fig_heatmap = draw_heatmap_streamlit(
                    plot_df,
                    value_col=metric_option,
                    title=f"北京市朝阳区：{metric_option}热力图（{title_suffix}）",
                    vmin=vmin,
                    vmax=vmax,
                    show_labels=True,
                    label_fontsize=7,
                    cmap_name="OrRd",
                )
                st.pyplot(fig_heatmap)

                heatmap_table = plot_df[["街道", "总呼叫量", "呼叫密度"]].copy()
                heatmap_table = heatmap_table.sort_values(by=metric_option, ascending=False, na_position="last")
                st.dataframe(heatmap_table)
        st.markdown("---")

    # =========================
    # 功能标签：地址类别分布
    # 模块：地址类别饼图
    # =========================
    if "地址类别分布" in selected_modules and "地址类别" in df.columns:
        st.subheader("地址类别分布")
        addr_counts = df["地址类别"].value_counts()

        if addr_counts.empty:
            st.info("当前筛选条件下没有地址类别数据。")
        else:
            fig3, ax3 = plt.subplots(figsize=(6.2, 4.6))
            wedges, _, _ = ax3.pie(
                addr_counts.values,
                labels=None,
                autopct="%1.1f%%",
                pctdistance=0.72,
                textprops={"fontsize": 9}
            )
            ax3.set_title("地址类别占比")
            ax3.legend(
                wedges,
                addr_counts.index,
                title="地址类别",
                loc="center left",
                bbox_to_anchor=(1.02, 0.5),
                fontsize=9,
                title_fontsize=9
            )
            st.pyplot(fig3)

            st.markdown("**分析结论**")
            top_addr = addr_counts.idxmax()
            top_ratio = addr_counts.max() / addr_counts.sum() * 100 if addr_counts.sum() > 0 else 0
            st.write(f"1. 占比最高的地址类别：{top_addr}。")
            st.write(f"2. 占比约为 {top_ratio:.1f}%。")


        st.markdown("---")

    # =========================
    # 功能标签：区域内外分析
    # 模块：区域内外指标
    # =========================
    if "区域内外分析" in selected_modules and "任务区域" in df.columns:
        st.subheader("区域内外任务分布")
        region_counts = df["任务区域"].value_counts()
        chaoyang_count = int(region_counts.get("朝阳区任务", 0))
        outer_count = int(region_counts.get("其他区", 0))
        chaoyang_ratio = chaoyang_count / len(df) * 100 if len(df) > 0 else 0

        left_col, right_col = st.columns([1, 1.2])

        with left_col:
            st.metric("朝阳区任务数", f"{chaoyang_count:,}")
            st.metric("其他区任务数", f"{outer_count:,}")
            st.metric("朝阳区任务占比", f"{chaoyang_ratio:.1f}%")

        region_counts = df["任务区域"].value_counts()

        if region_counts.empty:
            st.info("当前筛选条件下没有区域内外任务数据。")
        else:
            with right_col:
                fig_region, ax_region = plt.subplots(figsize=(8, 5))
                ax_region.pie(region_counts.values, labels=region_counts.index, autopct="%1.1f%%")
                ax_region.set_title("朝阳区任务 vs 其他区")
                st.pyplot(fig_region)

    # =========================
    # 功能标签：区域内外分析
    # 模块：区域内外月度趋势
    # =========================
    if "区域内外分析" in selected_modules and "任务区域" in df.columns and "month" in df.columns:
        st.subheader("区域内外月度任务趋势")

        region_trend_option = st.radio(
            "选择区域趋势展示方式",
            ["区域内外", "区域内", "区域外"],
            horizontal=True,
            key="region_trend_option"
        )

        monthly_region = df.groupby(["month", "任务区域"]).size().unstack(fill_value=0).sort_index()

        if monthly_region.empty:
            st.info("当前筛选条件下没有区域内外月度趋势数据。")
        else:
            plot_region_df = monthly_region.copy()

            if region_trend_option == "区域内":
                if "朝阳区任务" in plot_region_df.columns:
                    plot_region_df = plot_region_df[["朝阳区任务"]]
                else:
                    plot_region_df = pd.DataFrame(index=plot_region_df.index)
            elif region_trend_option == "区域外":
                if "其他区" in plot_region_df.columns:
                    plot_region_df = plot_region_df[["其他区"]]
                else:
                    plot_region_df = pd.DataFrame(index=plot_region_df.index)

            if plot_region_df.empty or plot_region_df.shape[1] == 0:
                st.info("当前筛选条件下没有可展示的区域趋势数据。")
            else:
                fig_region_trend, ax_region_trend = plt.subplots(figsize=(10, 4))
                for col in plot_region_df.columns:
                    ax_region_trend.plot(plot_region_df.index, plot_region_df[col], marker="o", label=col)
                ax_region_trend.set_xlabel("月份")
                ax_region_trend.set_ylabel("任务量")
                ax_region_trend.set_title(f"月度任务趋势（{region_trend_option}）")
                ax_region_trend.legend()
                plt.xticks(rotation=45)
                st.pyplot(fig_region_trend)

                st.markdown("**分析结论**")
                for col in plot_region_df.columns:
                    st.write(f"- {col} 最高月份：{plot_region_df[col].idxmax()}，峰值 {int(plot_region_df[col].max())}。")
        st.markdown("---")


    # =========================
    # 功能标签：支援类
    # 模块：外部支援
    # =========================
    if "外部支援" in selected_modules and "出车分站" in df.columns:
        st.subheader("外部支援分析")

        # ---- 站点规范化 ----
        station_norm = (
            df["出车分站"].astype(str)
              .str.replace(r"[—–－]", "-", regex=True)
              .str.replace(r"\s+", "", regex=True)
        )

        df_ext = df.copy()
        df_ext["station_norm"] = station_norm

        # ---- 朝阳站点识别：以“朝”开头视为自有 ----
        df_ext["is_chaoyang_station"] = df_ext["station_norm"].str.startswith("朝", na=False)

        df_ext["station_type"] = df_ext["is_chaoyang_station"].map(
            {True: "朝阳自有", False: "外援"}
        )

        # ---- 总体统计 ----
        total_tasks = len(df_ext)
        external_tasks = int((~df_ext["is_chaoyang_station"]).sum())
        local_tasks = int(df_ext["is_chaoyang_station"].sum())

        ratio = external_tasks / total_tasks if total_tasks > 0 else 0

        left_col, right_col = st.columns([1, 1.2])

        with left_col:
            st.metric("总任务量", f"{total_tasks:,}")
            st.metric("外援执行量", f"{external_tasks:,}")
            st.metric("外援占比", f"{ratio:.1%}")

        # ---- 外援占比环形图 ----
        labels = ["朝阳自有执行", "外援执行"]
        values = [local_tasks, external_tasks]

        with right_col:
            fig_donut, ax_donut = plt.subplots(figsize=(5, 5))
            ax_donut.pie(
                values,
                labels=labels,
                startangle=90,
                wedgeprops=dict(width=0.35)
            )
            ax_donut.set_title("外援依赖程度")
            st.pyplot(fig_donut)

        # ---- 外援站点 Top20 ----
        st.markdown("**TOP20 外援分站支援次数**")

        top_external = (
            df_ext.loc[~df_ext["is_chaoyang_station"], "station_norm"]
                .value_counts()
                .head(20)
                .rename_axis("外援分站")
                .reset_index(name="支援次数")
        )

        if top_external.empty:
            st.info("当前筛选条件下没有外援站点数据。")
        else:
            chart_col, table_col = st.columns([1.4, 1])
            fig_bar, ax_bar = plt.subplots(figsize=(10, 6))

            plot_df = top_external.sort_values("支援次数")

            ax_bar.barh(plot_df["外援分站"], plot_df["支援次数"])
            ax_bar.set_title("TOP20 外援分站支援频次")
            ax_bar.set_xlabel("支援次数")

            with chart_col:
                st.pyplot(fig_bar)

            with table_col:
                st.dataframe(top_external)

            st.write("**分析结论**")
            top3_external = top_external.head(3)
            for _, row in top3_external.iterrows():
                st.write(f"- {row['外援分站']}：{int(row['支援次数'])} 次。")
        st.markdown("---")


else:
    st.info("请先上传 Excel 或 CSV 文件。")
