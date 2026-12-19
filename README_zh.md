# Name That LLM

[English](README.md) | **简体中文** | [**在线交互展示页（中文 / EN）**](https://fanwu-long.github.io/name-that-llm/)

面向 Kaggle **Name That LLM** 竞赛的 18 类大模型文本溯源工程（评测指标：Macro-Averaged Recall / 宏平均召回率）。

**这个项目做什么？**  
输入一段由 6 个主流模型家族（GPT、Claude、Gemini、Qwen、GLM、Kimi）共 18 个大模型之一生成的文本，系统融合 **多骨干网络逐 Token 对数似然比**、**阻尼 Sinkhorn 边缘校准**、**同 Prompt 精确单射动态规划** 以及 **20 万维零 GPU 正交字符/排版特征**，输出高置信度模型归属预测；所有迭代严格经过自动化实验门禁（Spec Gate）校验。

![Public LB](https://img.shields.io/badge/Public_LB-0.752_verified_%E2%86%92_0.76%2B_queued-2ea043)
![Tests](https://img.shields.io/badge/tests-31%20passing%20(Py%203.10%20%26%203.14)-2ea043)
![Spec Gate](https://img.shields.io/badge/spec--gate-5%2F5%20verified-6e7681)

![Kaggle 迭代曲线与防过拟合门禁记录](docs/assets/lb_progression_story.png)

---

## 核心诊断案例：为什么零 GPU 的 `E05` 打赢了 GPU 微调的 `E04`？

对冻结的 `Qwen3.8-27B` 在 2,699 条官方训练样本上的 OOF 预测进行 18×18 混淆审计后，我们发现：**61.5% 的全部错误（549/893）发生在同家族内部**，而 **Gemini 家族内部错误占比高达 97.9%（188/192）**——仅 `gemini-3.7-flash` 与 `gemini-3.8-flash` 互混就占了 99 条错误。

![Gemini-4 错误诊断与 E04 vs E05 对比](docs/assets/forensics_case_study.png)

- **`E04`（RTX 5070 Ti `Qwen3-4B` 类别标签 QLoRA）— 被门禁拦截（`-0.0011` OOF）**：生成式 Next-Token 交叉熵把约 99.9% 的梯度浪费在通用内容词上，而非 4 个作者标签 Token，边缘增益为负，直接拦截未浪费提交次数。
- **`E05a`（`ModernBERT-Large`，395M）— 早停（`0.257` val BA）**：在 2,159 条样本上欠拟合，第 0 折第 2 轮果断止损。
- **`E05`（零 GPU 200,022 维正交风格特征 + 2.7 万严格去重外部池）— 通过门禁（`+0.0067` 嵌套 5 折 CV / `+0.0117` Gemini-4）**：BPE 分词会抹平细粒度字符与标点习惯；子词级 `char_wb (2–5)` + `word (1–2)` + 22 维显式排版统计（破折号、弯引号、Markdown/列表密度）在严格去重（`cos < 0.70`）的 2.7 万样本上训练后，与神经网络形成强正交互补。导出为仅 `14.5 MB` 的纯 NumPy 轻量包（CPU 推理约 2 秒、零显存），已提交 Kaggle `#60063497`。

---

## 竞赛迭代与工程决策记录

完整思考与实验复盘见：[**`docs/COMPETITION_THINKING.md`**](docs/COMPETITION_THINKING.md)

| 阶段 | 实验记录 | 核心诊断与工程结果 |
|---|---|---|
| 1 | [`E01`](experiments/E01_overfit_trap_oof_vs_lb.json)（`rejected`） | 激进后处理将 5 折 OOF 虚高到 `0.7365` 但公榜暴跌至 `0.508` → 固化 Spec Gate（`OOF − LB ≤ 0.030`、严格 `GroupKFold(prompt_id)`）。 |
| 2 | [`E02`](experiments/E02_multi_reader_0730.json) → [`E03`](experiments/E03_multi_backbone_0752_anchor.json)（`accepted`） | 切换至多骨干因果语言模型对数似然比 + 阻尼 Sinkhorn 校准（公榜 `0.730` 实测 → `0.752` 锚点 `#60050182`）。 |
| 3 | [`prompt_grouping.py`](llm_forensics/calibration/prompt_grouping.py) | 利用赛题结构：同 Prompt 精确单射动态规划 + ATLAS 同题兄弟样本 Fisher LDA 对比。 |
| 4 | 18×18 混淆矩阵审计 | 定位出 Gemini-4 家族内混淆是全赛最大未解决失分区。 |
| 5 | [`E04`](experiments/E04_gemini4_classlm_qlora.json)（`rejected`） | 诚实记录负结果（`-0.0011`），由自动化门禁阻断提交。 |
| 6 | [`E05`](experiments/E05_orthogonal_stylometry_27k.json)（`accepted`） | 零 GPU 20 万维正交风格特征在 `27B+S+LL` 上保质量叠加实现整体 `+0.0059`、Gemini-4 `+0.0117` → 提交 `#60063497`。 |

<details>
<summary>展开查看：冻结 Qwen3.8-27B 18×18 混淆矩阵热力图（2,699 条 OOF 样本）</summary>

<br/>

![18x18 混淆矩阵热力图](docs/assets/confusion_family_heatmap.png)

</details>

---

## 系统多阶段取证架构（`v2.0`）

![Name That LLM 多阶段架构图](docs/assets/architecture_forensics_pipeline.png)

```mermaid
flowchart LR
    TXT["待溯源文本集合<br/>(6 大家族 · 18 个候选大模型)"] --> R1["神经读者分支 (GPU)<br/>多骨干逐 Token 对数似然比<br/>+ 54 维标签差分特征"]
    TXT --> R2["零 GPU E05 正交风格分支<br/>char_wb(2–5) + word(1–2) + 22 维显式排版指纹<br/>(OrthogonalStylometryClassifier · 0 GB 显存)"]
    R1 --> FUSE["家族质量守恒融合层<br/>严格保持跨家族 logsumexp 不变量"]
    R2 --> FUSE
    FUSE --> OT["阻尼 Sinkhorn 最优传输校准<br/>对齐类边缘先验 · 优化宏平均召回"]
    OT --> MATCH["同 Prompt 精确单射匹配<br/>Hungarian O(C³) + 兄弟样本 Fisher LDA"]
    MATCH --> GATE{"Spec Gate 门禁<br/>GroupKFold(prompt_id) · OOF−LB ≤ 0.030"}
    GATE -- "通过" --> OUT["企业级文本取证交付<br/>CLI inspect · FastAPI /api/forensics/* · 审计报告"]
```

---

## 真实业务落地场景

- **AI 生成内容合规审计与来源取证**：零显存运行 `llm-forensics inspect` 或 FastAPI 微服务（`POST /api/forensics/inspect`），毫秒级提取 22 维子词/排版结构指纹（破折号、弯引号、空格标点、Markdown 排版密度）。
- **大模型合成数据池去污染与评测审计**：通过 `POST /api/forensics/calibrate` 结合阻尼 Sinkhorn 边缘校准与精确单射匹配，快速识别无标注合成数据来源分布。
- **防过拟合实验门禁治理**：强制 `OOF − LB ≤ 0.030` 与按 `prompt_id` 严格分组留出，完整留存 `E01`/`E04` 负向控制实验，防止昂贵 GPU 微调盲目上线。

---

## 快速安装与离线校验

```bash
# 安装轻量 CPU 包（0 GB 显存，仅需 numpy, pandas, scipy, scikit-learn）
pip install -e .

# 一键运行 31 项单测 + 5/5 Spec Gate + README 链接核验
python scripts/run_ci.py

# 对任意文本提取 22 维 AI 排版取证指纹
llm-forensics inspect --text "## 结论\n\n- **核心发现** — “排版指纹”检测！"

# 运行本地 Sinkhorn 校准与精确单射匹配演示
llm-forensics demo-calibrate

# 可选：启动轻量 FastAPI 取证审计微服务
pip install -e ".[web]" && llm-forensics serve --host 127.0.0.1 --port 8080
```
