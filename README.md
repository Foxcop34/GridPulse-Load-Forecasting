# ⚡ GridPulse Pro — 智能电网短期负荷预测与调度推演平台

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Residual%20Stacking-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Conv1D--BiGRU--Attn-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![JavaFX](https://img.shields.io/badge/JavaFX-Desktop%20Legacy-007396)](https://openjfx.io/)

> 从 **省级优秀大学生创新创业训练计划项目（2022–2023，ConvLSTM2D + JavaFX）** 出发，历经系统复盘、消融实验与工程重构，演进为面向真实电力日前调度的 **概率负荷预测、多模型竞技与极端天气推演平台**。

---

## 核心亮点

- **严格因果特征工程（Zero Leakage）**：面向日前 24h 多步预测，所有历史滞后（`lag_24/48/72/168/336`）与滑动统计量严格 `shift(>=24)`；引入 $\sin/\cos$ 周期编码、制冷/制热度数（CDD/HDD）刻画 U 型空调采暖负荷曲线、温差 $\Delta T_{24}/\Delta T_{168}$ 与锚点节假日/周末修正；自动门控单年数据下的 OOD 年周期特征。
- **残差学习 6 模型竞技场**：统一采用周同比残差目标 $\Delta y_t = y_t - y_{t-168}$，打破决策树无法外推的天花板并消除神经网络分布偏移，同场盲测 `Seasonal Naive`、`Residual Ridge`、`Residual MLP`、`Residual HistGBR`、`Residual ExtraTrees` 与异构 `Stacking` 融合模型。
- **CQR + Online ACI 共形不确定性量化**：基于 Pinball Loss 输出 $P_{10}/P_{50}/P_{90}$ 概率区间，结合 **Conformalized Quantile Regression（NeurIPS 2019）** 与 **Online Adaptive Conformal Inference（NeurIPS 2021）** 实现有限样本动态校准。
- **跨季节 5 折 Walk-Forward 滚动交叉验证**：消除单月测试偏差，覆盖 8 月夏峰至 12 月寒冬。
- **可解释性（XAI）+ 跨季节 What-If 极端天气推演**：提供 Top-10 Permutation Importance 与夏/秋/冬三季可切换的 72h 温湿/降雨/节假日反事实推演与电网调度预警。
- **深度序列架构模块**：[`ml/`](ml/) 同步提供升级版 `Conv1D + BiGRU + Cross-Attention`（融合未来已知协变量）与修复后的原版 `ConvLSTM2D`。

---

## 核心实测结果

### 1. 跨季节 5 折 Expanding-Window Walk-Forward CV（8 月夏峰 → 12 月寒冬）

| 折次 | 测试时段 | 季节场景 | Seasonal Naive | Residual Ridge | Residual HistGBR | Residual ExtraTrees | **异构融合模型** | 融合日峰值 MAPE |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Fold 1 | 2023-08-04 ~ 09-02 | 盛夏空调高峰 | 6.57% | 3.06% | 3.12% | 3.36% | **3.12%** | 2.85% |
| Fold 2 | 2023-09-03 ~ 10-02 | 夏秋剧烈换季 | 8.12% | 3.23% | 3.30% | 3.23% | **3.03%** | 2.48% |
| Fold 3 | 2023-10-03 ~ 11-01 | 国庆+深秋降温 | 6.82% | 3.04% | 2.88% | 2.36% | **2.40%** | 1.95% |
| Fold 4 | 2023-11-02 ~ 12-01 | 秋冬过渡 | 3.01% | 3.33% | 2.45% | 2.16% | **2.24%** | 1.77% |
| Fold 5 | 2023-12-02 ~ 12-31 | 寒潮采暖激增 | 6.89% | 3.63% | 3.63% | 3.44% | **3.39%** | 3.59% |
| **5 折均值** | **全 5 个月** | **跨季节汇总** | **6.28%** | **3.26%** | **3.08%** | **2.91%** | **2.84%** | **2.53%** |

> 跨季节平均 MAPE 较上周同期基线 **相对下降 54.8%**（`6.28% → 2.84%`），并在 5 折均值上全面击败所有单模型。

### 2. 单月滚动测试集 & CQR-ACI 不确定性校准

- **Residual ExtraTrees**：`RMSE = 231.83 kW` · `MAPE = 2.20%` · `R² = 0.8133` · **日峰值 MAPE `1.82%`**
- **异构 Stacking + CQR-ACI**：`RMSE = 241.23 kW` · `MAPE = 2.38%` · `R² = 0.7978` · **日峰值 MAPE `2.29%`**
- **80% 置信区间覆盖率（PICP）**：未校准 `68.8%` → **CQR-ACI 校准后 `81.0%`**
- **极端高温推演（7 月典型日，ΔT +0.22）**：峰值负荷 **`+1113.2 kW (+11.27%)`**，自动触发 **「高危预警」**

---

## 项目目录结构

```text
├── gridpulse-pro/                         # [旗舰版] 全栈智能电网预测与调度推演平台
│   ├── backend/
│   │   ├── data_pipeline.py               # 单/多变量自适应解析、缺失插值与异常体检
│   │   ├── feature_store.py               # 严格因果电力特征工程（CDD/HDD、温差、锚点修正）
│   │   ├── models.py                      # 残差 6 模型竞技场、CQR-ACI、5 折 CV、What-If 引擎
│   │   └── server.py                      # 轻量级 HTTP REST 服务与 SPA 托管
│   ├── frontend/index.html                # 零外部 CDN 依赖的暗色交互式大屏
│   └── requirements.txt
├── ml/                                    # [深度学习模块] TensorFlow/Keras 序列预测
│   ├── train_and_forecast.py              # 多尺度 Conv1D-BiGRU-CrossAttention + LightGBM 融合
│   ├── features.py / metrics.py           # 防泄露归一化与电力专项评估指标
│   ├── conv_lstm_forecast.py              # 重构并修复滑窗 Bug 的原版 ConvLSTM2D
│   ├── lstm_baseline.py                   # 单变量双层堆叠 LSTM 基线
│   └── requirements.txt
├── desktop-app/                           # [大创桌面端] 重构后的 JavaFX + Maven 三页客户端
├── data/                                  # 数据集与输出样例
│   ├── raw/
│   │   ├── household_power_consumption_days.csv  # 8760h × 7 维（负荷+气象+日历）
│   │   └── hourly_load_2016.csv                  # 2016 年小时级单变量负荷数据
│   └── outputs/
├── models/                                # 预训练 ConvLSTM2D 权重 (.h5)
├── docs/                                  # 技术分析与演进报告
│   ├── Improvement_Ideas_and_Ablation_Analysis.md
│   └── Project_Evolution_Design_Report.md
└── Dockerfile                             # 一键容器化部署配置
```

---

## 快速开始

### 1. 运行 GridPulse Pro 交互式 Web 平台（推荐，仅需数秒）

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r gridpulse-pro/requirements.txt
python gridpulse-pro/backend/server.py
```

启动后浏览器打开 `http://127.0.0.1:8080` 即可体验 **调度预测总览（含 P10–P90 置信带与 XAI）**、**多模型竞技场 & 5 折滚动 CV**、**跨季节 What-If 极端天气推演** 以及 **数据中心与 CSV 导出**。

### 2. Docker 一键部署（适配 Render / Hugging Face Spaces / 云服务器）

```bash
docker build -t gridpulse-pro .
docker run -p 8080:8080 gridpulse-pro
```

### 3. 运行 TensorFlow 深度序列模型（`ml/`）

```bash
pip install -r ml/requirements.txt
python ml/train_and_forecast.py --arch conv1d_bigru_attn --lookback 168 --epochs 40
```

### 4. 运行原版重构 JavaFX 桌面端（需要 JDK 19+）

```bash
cd desktop-app
./mvnw clean javafx:run
```

---

## 技术报告与演进文档

- [改进方案的思想来源、消融实验结论与多维度对比结构文档](docs/Improvement_Ideas_and_Ablation_Analysis.md)
- [项目全生命周期演进报告（V0 → V1 → V2 → V3 架构决策记录）](docs/Project_Evolution_Design_Report.md)
