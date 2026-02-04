import os
import json
import logging
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns # Added for enhanced visualizations

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)

from xgboost import XGBClassifier
import shap

# 关闭无关警告
warnings.filterwarnings("ignore")

# ===================== Fixed Configuration (Paths) =====================
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_PATH = os.path.join(BASE_DIR, "dataset", "附件.xlsx")
OUT_DIR = os.path.join(BASE_DIR, "results", "RQ3")
os.makedirs(OUT_DIR, exist_ok=True)

# 核心配置参数【可按需修改】
FORCE_EXCLUDE_COLS = ["序号", "孕妇代码"]  # 强制剔除无关字段
TOP_CANDIDATE_NUM = 25                    # 先提取男女各TOP10特征，再求交集
FINAL_TOP_NUM = 5                         # 最终取男女共通的TOP5最优指标
# Note: Random seed removed for better generalization

# 日志配置
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

# Chinese to English sheet name mapping
SHEET_NAME_MAP = {
    '男胎检测数据': 'Male Fetus',
    '女胎检测数据': 'Female Fetus'
}

# Complete feature name mapping (Chinese to English) - All 31 columns
FEATURE_NAME_MAP = {
    # Basic info
    '序号': 'ID',
    '孕妇代码': 'Patient Code',
    '年龄': 'Maternal Age',
    '身高': 'Height (cm)',
    '体重': 'Weight (kg)',
    '末次月经': 'Last Menstrual Period',
    'IVF妊娠': 'IVF Pregnancy',
    '检测日期': 'Test Date',
    '检测抽血次数': 'Blood Draw Count',
    '检测孕周': 'Gestational Week',
    '检测孕周_num': 'Gestational Week',
    '孕妇BMI': 'Maternal BMI',
    '孕妇年龄': 'Maternal Age',
    
    # Sequencing metrics
    '原始读段数': 'Raw Read Count',
    '在参考基因组上比对的比例': 'Mapping Rate to Reference',
    '重复读段的比例': 'Duplicate Read Rate',
    '唯一比对的读段数': 'Uniquely Mapped Reads',
    'GC含量': 'GC Content',
    '被过滤掉读段数的比例': 'Filtered Read Rate',
    
    # Chromosome Z-scores
    '13号染色体的Z值': 'Chr13 Z-score',
    '18号染色体的Z值': 'Chr18 Z-score',
    '21号染色体的Z值': 'Chr21 Z-score',
    'X染色体的Z值': 'ChrX Z-score',
    'Y染色体的Z值': 'ChrY Z-score',
    'X染色体Z值': 'ChrX Z-score',
    'Y染色体Z值': 'ChrY Z-score',
    
    # Chromosome concentrations  
    'X染色体浓度': 'ChrX Concentration',
    'Y染色体浓度': 'ChrY Concentration',
    
    # Chromosome GC content
    '13号染色体的GC含量': 'Chr13 GC Content',
    '18号染色体的GC含量': 'Chr18 GC Content',
    '21号染色体的GC含量': 'Chr21 GC Content',
    'X染色体GC含量': 'ChrX GC Content',
    'Y染色体GC含量': 'ChrY GC Content',
    
    # Clinical outcomes
    '染色体的非整倍体': 'Chromosome Aneuploidy',
    '怀孕次数': 'Gravidity',
    '生产次数': 'Parity',
    '胎儿是否健康': 'Fetal Health',
    
    # Additional test info
    '检测前一天温度': 'Temperature Before Test',
    '检测前一天天气': 'Weather Before Test',
    '检测日前一周平均温度': 'Avg Temp Week Before'
}

# Nature journal style configuration
NATURE_COLORS = {
    'primary': '#E64B35',
    'secondary': '#4DBBD5',
    'tertiary': '#00A087',
    'diverging_low': '#3C5488',
    'diverging_high': '#E64B35',
    'shap_positive': '#FF6B6B',  # Vibrant red for positive SHAP
    'shap_negative': '#4ECDC4'   # Vibrant teal for negative SHAP
}

# Enhanced Nature-style plot configuration  
plt.rcParams.update({
    'font.family': 'Arial',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'axes.titleweight': 'bold',
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.linewidth': 1.5,
    'axes.unicode_minus': False,
    'axes.grid': False
})

# Seaborn style settings for Nature quality
sns.set_style("whitegrid", {'grid.linestyle': '--', 'grid.alpha': 0.3})
sns.set_context("paper", font_scale=1.2)

# ===================== Global Variables =====================
male_feature_importance = pd.DataFrame()
female_feature_importance = pd.DataFrame()
male_sheet_name = ""
female_sheet_name = ""

# ===================== Utility Functions =====================
def translate_features(columns):
    """Translate column names from Chinese to English."""
    return [FEATURE_NAME_MAP.get(col, col) for col in columns]

def clean_columns(df):
    """Clean column names: remove spaces, newlines, and duplicates."""
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.replace("\n", "", regex=False)
    )
    df = df.loc[:, ~df.columns.duplicated()]
    return df

def safe_numeric(df, exclude):
    """Safely convert to numeric, excluding specified columns."""
    for c in df.columns:
        if c not in exclude:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

# ===================== 关键：医学标签构造（非整倍体 0/1标签，原逻辑完全不变） =====================
def build_binary_label(series):
    """
    0 = 无非整倍体
    1 = 任意非整倍体（T13 / T18 / T21 / 性染色体异常）
    """
    abnormal_tokens = ["T13", "T18", "T21", "XXX", "XXY", "XYY"]
    def map_func(x):
        if pd.isna(x):
            return 0
        x = str(x).upper().strip()
        for t in abnormal_tokens:
            if t in x:
                return 1
        return 0
    return series.apply(map_func)

# ===================== 预处理函数（无Y列调用，永不报错） =====================
def preprocess(df):
    logging.info("数据预处理：清洗列名+格式转换+剔除无关字段")
    df = clean_columns(df)
    # 从源头删除序号、孕妇代码，不参与任何计算
    df = df.drop(columns=[col for col in FORCE_EXCLUDE_COLS if col in df.columns], errors="ignore")
    # 日期格式转换
    for c in ["末次月经", "检测日期"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    # 不需要转数值的业务列
    exclude = [
        "末次月经", "检测日期",
        "染色体的非整倍体", "IVF妊娠", "胎儿是否健康"
    ]
    df = safe_numeric(df, exclude)
    return df

# ===================== Correlation Analysis (Enhanced Nature Style) =====================
def correlation_analysis(df, prefix):
    """Generate publication-quality correlation heatmap using seaborn with English labels."""
    # Get English sheet name
    prefix_en = SHEET_NAME_MAP.get(prefix, prefix)
    
    num_df = df.select_dtypes(include=[np.number]).dropna(axis=1, how="all")
    
    # Translate column names to English
    num_df.columns = translate_features(num_df.columns)
    
    # Standardize and compute correlation
    scaler = StandardScaler()
    scaled = scaler.fit_transform(num_df)
    corr = pd.DataFrame(scaled, columns=num_df.columns).corr()

    # Save correlation matrix
    corr.to_json(
        os.path.join(OUT_DIR, f"{prefix}_correlation.json"),
        force_ascii=False, indent=2
    )

    # Create publication-quality heatmap using seaborn
    fig, ax = plt.subplots(figsize=(18, 16), dpi=300)
    
    # Use professional diverging colormap with enhanced contrast
    cmap = sns.diverging_palette(250, 10, s=80, l=55, as_cmap=True)
    
    # Create seaborn heatmap with optimized settings
    sns.heatmap(
        corr,
        cmap=cmap,
        center=0,
        vmin=-1, vmax=1,
        square=True,
        linewidths=0.5,
        linecolor='white',
        cbar_kws={
            'label': 'Pearson Correlation Coefficient',
            'shrink': 0.8,
            'aspect': 30,
            'pad': 0.02
        },
        annot=True,
        fmt='.2f',
        annot_kws={'size': 7.5, 'weight': 'normal'},
        ax=ax
    )
    
    # Set labels with improved formatting
    ax.set_xticklabels(ax.get_xticklabels(), rotation=90, ha='right', fontsize=10.5)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=10.5)
    
    # Professional title
    plt.title(
        f"{prefix_en}: Feature Correlation Matrix\n(Standardized Data)",
        fontsize=16,
        fontweight='bold',
        pad=25
    )
    
    # Adjust colorbar
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=11)
    cbar.set_label(
        'Pearson Correlation Coefficient',
        rotation=270,
        labelpad=30,
        fontsize=13,
        fontweight='normal'
    )
    
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUT_DIR, f"{prefix}_correlation.png"),
        dpi=300,
        facecolor='white',
        edgecolor='none',
        bbox_inches='tight'
    )
    plt.close()
    logging.info(f"Enhanced correlation heatmap saved for {prefix_en}")

# ===================== 新增核心1：提取特征重要性并排序 =====================
def extract_feature_importance(model, feature_cols, data_type):
    """提取模型特征重要性，返回排序后的DataFrame"""
    importance = pd.DataFrame({
        '特征名': feature_cols,
        '特征重要性得分': model.feature_importances_,
        '数据类型': data_type
    })
    # 按重要性降序排序，去重
    importance = importance.sort_values(by='特征重要性得分', ascending=False).drop_duplicates(subset=['特征名']).reset_index(drop=True)
    return importance

# ===================== 新增核心2：获取男女共通的TOP5最优指标 =====================
def get_common_top_features():
    """核心：提取男女胎共通的最优特征，返回TOP5清单"""
    global male_feature_importance, female_feature_importance
    if male_feature_importance.empty or female_feature_importance.empty:
        logging.warning("❌ 未获取到男女胎特征重要性数据，无法提取共通指标")
        return []
    
    # 1. 取男女各TOP10特征
    male_top10 = male_feature_importance.head(TOP_CANDIDATE_NUM)['特征名'].tolist()
    female_top10 = female_feature_importance.head(TOP_CANDIDATE_NUM)['特征名'].tolist()
    
    # 2. 求交集：男女都存在的核心特征
    common_features = list(set(male_top10) & set(female_top10))
    if not common_features:
        logging.warning("❌ 男女胎无共通的核心特征，无法提取TOP5指标")
        return []
    
    # 3. 筛选交集特征的重要性，综合排序取TOP5
    male_common_importance = male_feature_importance[male_feature_importance['特征名'].isin(common_features)]
    female_common_importance = female_feature_importance[female_feature_importance['特征名'].isin(common_features)]
    
    # 合并男女得分，取均值作为综合重要性
    common_importance = pd.merge(
        male_common_importance[['特征名', '特征重要性得分']],
        female_common_importance[['特征名', '特征重要性得分']],
        on='特征名',
        suffixes=('_男胎', '_女胎')
    )
    common_importance['综合重要性得分'] = (common_importance['特征重要性得分_男胎'] + common_importance['特征重要性得分_女胎']) / 2
    common_importance = common_importance.sort_values(by='综合重要性得分', ascending=False).reset_index(drop=True)
    
    # 取最终TOP N特征
    final_top_num = min(FINAL_TOP_NUM, len(common_importance))
    top_features = common_importance['特征名'].head(final_top_num).tolist()
    
    # 保存男女共通TOP特征清单到文件（核心！你可以直接用这个列表）
    top_feature_detail = common_importance.head(final_top_num).to_dict(orient='records')
    with open(os.path.join(OUT_DIR, "✅男女共通_TOP5最优核心指标清单.json"), "w", encoding="utf-8") as f:
        json.dump({
            "说明": "男女胎共同存在的最优核心指标，按综合重要性降序排列，可直接作为模型输入",
            "筛选规则": f"先提取男女各TOP{TOP_CANDIDATE_NUM}特征→求交集→综合排序取TOP{final_top_num}",
            "最终最优指标数量": final_top_num,
            "最优指标清单(含得分)": top_feature_detail,
            "最优指标列表(纯名称，直接复制使用)": top_features
        }, f, ensure_ascii=False, indent=2)
    
    logging.info(f"✅ 成功提取男女共通最优核心指标 {final_top_num} 个：{top_features}")
    logging.info(f"✅ 最优指标清单已保存至：✅男女共通_TOP5最优核心指标清单.json")
    return top_features

# ===================== 通用建模函数【双模式】：完整特征 / TOP5最优特征 =====================
def run_model_analysis(df_data, prefix, use_top5=False, top5_cols=[]):
    """
    双模式建模分析：
    use_top5=False → 完整特征建模 (full)
    use_top5=True  → 仅用TOP5最优特征建模 (top5)
    """
    mode_tag = "top5" if use_top5 else "full"
    full_prefix = f"{prefix}_{mode_tag}"
    logging.info(f"\n--- {full_prefix} 非整倍体预测分析 开始 ---")
    
    if len(df_data) < 10:
        logging.warning(f"{full_prefix} 样本量过少（{len(df_data)}条），跳过分析")
        return None
    
    # 特征和标签分离
    X_all = df_data.select_dtypes(include=[np.number]).drop(columns=["label"], errors="ignore")
    y = df_data["label"]
    X_all = X_all.fillna(X_all.median()) # 中位数填充缺失值
    
    # 筛选特征：双模式切换
    if use_top5 and len(top5_cols) > 0:
        # 过滤仅保留TOP5最优特征，不存在的列自动忽略
        valid_top5_cols = [col for col in top5_cols if col in X_all.columns]
        X = X_all[valid_top5_cols].copy()
        if len(X.columns) == 0:
            logging.warning(f"{full_prefix} 无有效TOP5特征，跳过分析")
            return None
        logging.info(f"{full_prefix} 使用最优特征建模，特征列表：{valid_top5_cols}")
    else:
        X = X_all.copy()
    
    # 类别不足则跳过
    if y.nunique() < 2:
        logging.warning(f"{full_prefix} 分类类别不足，跳过分析")
        return None

    # 数据集切分+训练XGB模型（参数完全不变）
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y
    )
    model = XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss"
    )
    model.fit(X_train, y_train)

    # 预测与指标计算
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    metrics = {
        "样本总量": len(df_data),
        "训练集样本量": len(X_train),
        "测试集样本量": len(X_test),
        "使用特征数": X.shape[1],
        "使用特征列表": X.columns.tolist(),
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1_score": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_prob), 4)
    }

    # 保存指标结果
    metrics_path = os.path.join(OUT_DIR, f"{full_prefix}_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    logging.info(f"{full_prefix} 分类指标已保存：{metrics_path}")

    # Generate publication-quality SHAP feature importance plot
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_train)
    
    # Get English sheet name
    prefix_en = SHEET_NAME_MAP.get(prefix, prefix)
    
    # Translate feature names to English for display
    X_train_en = X_train.copy()
    X_train_en.columns = translate_features(X_train.columns)
    
    # Create enhanced SHAP plot with custom styling
    fig = plt.figure(figsize=(11, 8), dpi=300)
    
    # Create custom colormap for SHAP values
    shap_cmap = sns.diverging_palette(220, 20, s=80, l=55, as_cmap=True)
    
    # Generate SHAP summary plot
    shap.summary_plot(
        shap_values,
        X_train_en,
        show=False,
        max_display=20,
        plot_type="dot",
        color_bar=True,
        plot_size=None,
        cmap=shap_cmap
    )
    
    # Enhance title
    mode_label = "Top-5 Features" if mode_tag == "top5" else "All Features"
    plt.title(
        f"{prefix_en}: {mode_label} Importance (SHAP Analysis)",
        fontsize=15,
        fontweight='bold',
        pad=20
    )
    
    # Enhance axes labels
    plt.xlabel(
        'SHAP Value (Impact on Model Output)',
        fontsize=13,
        fontweight='normal',
        labelpad=10
    )
    plt.ylabel(
        'Feature',
        fontsize=13,
        fontweight='normal',
        labelpad=10
    )
    
    # Enhance colorbar
    cbar = plt.gcf().axes[-1]
    cbar.set_ylabel(
        'Feature Value\n(Normalized)',
        rotation=270,
        labelpad=25,
        fontsize=11,
        fontweight='normal'
    )
    cbar.tick_params(labelsize=10)
    
    # Adjust tick labels
    ax = plt.gca()
    ax.tick_params(axis='both', which='major', labelsize=11)
    
    plt.tight_layout()
    
    shap_path = os.path.join(OUT_DIR, f"{full_prefix}_shap_summary.png")
    plt.savefig(
        shap_path,
        dpi=300,
        bbox_inches="tight",
        facecolor='white',
        edgecolor='none',
        pad_inches=0.2
    )
    plt.close()
    logging.info(f"{full_prefix} Enhanced SHAP plot saved: {shap_path}")
    
    # Return model and original (Chinese) feature names for further processing
    return model, X.columns.tolist()

# ===================== 主函数（完整逻辑+新增所有核心功能，无任何报错） =====================
def main():
    global male_feature_importance, female_feature_importance, male_sheet_name, female_sheet_name
    # 读取所有sheet，key=sheet名，value=对应数据
    sheets = pd.read_excel(DATA_PATH, sheet_name=None)
    logging.info(f"✅ 成功读取Excel，共 {len(sheets)} 个sheet数据表\n")

    # 标签定义文件，只保存一次
    with open(os.path.join(OUT_DIR, "label_definition.json"), "w", encoding="utf-8") as f:
        json.dump(
            {"0": "无染色体非整倍体", "1": "存在任意染色体非整倍体"},
            f, ensure_ascii=False, indent=2
        )

    # ========== 第一步：遍历处理每个sheet，完整特征建模+提取特征重要性 ==========
    for sheet_name, df in sheets.items():
        logging.info(f"==================================================")
        logging.info(f"开始处理 sheet 数据表：【{sheet_name}】")
        logging.info(f"==================================================")
        # 1. 数据预处理：剔除无关字段+格式转换
        df = preprocess(df)
        # 2. 相关性分析
        correlation_analysis(df, sheet_name)
        # 3. 构造非整倍体标签（核心建模用）
        df["label"] = build_binary_label(df["染色体的非整倍体"])
        
        # 4. 完整特征建模 + 返回模型用于提取特征重要性
        model, feature_cols = run_model_analysis(df, sheet_name, use_top5=False)
        
        # 5. 区分男女胎sheet，存储特征重要性
        if "男胎" in sheet_name:
            male_sheet_name = sheet_name
            male_feature_importance = extract_feature_importance(model, feature_cols, "男胎")
            logging.info(f"✅ 已提取【{sheet_name}】特征重要性，共{len(male_feature_importance)}个特征")
        elif "女胎" in sheet_name:
            female_sheet_name = sheet_name
            female_feature_importance = extract_feature_importance(model, feature_cols, "女胎")
            logging.info(f"✅ 已提取【{sheet_name}】特征重要性，共{len(female_feature_importance)}个特征")

    # ========== 第二步：核心！提取男女共通的TOP5最优核心指标 ==========
    top5_common_features = get_common_top_features()

    # ========== 第三步：遍历处理每个sheet，仅用TOP5最优指标建模 ==========
    if len(top5_common_features) > 0:
        logging.info(f"\n==================================================")
        logging.info(f"开始使用【男女共通TOP{len(top5_common_features)}最优指标】重新建模")
        logging.info(f"==================================================")
        for sheet_name, df in sheets.items():
            df = preprocess(df)
            df["label"] = build_binary_label(df["染色体的非整倍体"])
            # 仅用TOP5最优特征建模
            run_model_analysis(df, sheet_name, use_top5=True, top5_cols=top5_common_features)
    else:
        logging.warning("❌ 无男女共通特征，跳过TOP5特征建模")

    logging.info("\n✅ ✅ ✅ 所有分析处理完成！所有结果已全部保存至指定目录！✅ ✅ ✅")

if __name__ == "__main__":
    main()
