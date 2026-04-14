# TRACE-Agent

> **不要只因为 AI “预测对了” 就信任它。**  
> 在核安全这样的高风险场景里，更重要的是：**它的推理过程是否与领域知识一致。**

TRACE-Agent 是一个面向核电站 **SBLOCA（Small Break Loss of Coolant Accident，小破口失水事故）** 场景的可解释性审计框架。  
它不只输出模型结果，还会继续追问：

- 模型为什么会这样判断？
- 它关注的是不是正确的传感器与时间段？
- 它的“证据链”是否符合核安全机理？
- 如果证据和机理不一致，系统应不应该自动降级，转入人工核验？

项目采用四层结构：

1. **Perception**：Transformer 做时序预测，并给出不确定性  
2. **Reconstruction**：提取解释证据，包括特征重要性与注意力信息  
3. **Arbitration**：将 AI 证据与核安全知识库做空间-时间双重一致性校验  
4. **Synthesis**：生成面向专家/操作人员的可审计报告

---

## 主图总览

![TRACE-Agent 总览图](docs/images/trace-agent-overview.png)

上图表达的是 TRACE-Agent 的核心思想：

- 左侧：常规模型可以对传感器流做出预测
- 中间：即便预测数值正确，推理路径也可能发生 **Logic Fracture（逻辑断裂）**
- 右侧：TRACE-Agent 不直接相信模型输出，而是审计其证据是否与领域知识对齐，再决定给出 **Strong Advisory** 还是触发 **人工核验**

---

## 这个项目解决的真实问题

在安全关键场景中，传统模型评估往往只看：

- 准确率
- RMSE
- AUC
- 验证集表现

但这些指标不能回答一个更关键的问题：

> **模型到底是“因为理解了事故机理而预测正确”，还是“因为学到了某些偶然相关性而碰巧预测正确”？**

TRACE-Agent 的设计目标，就是把这个问题显式化。

举个简化例子：

- 如果 SBLOCA 真正关键的变量应该是 **压力下降、冷却剂流量变化、堆芯出口温度升高**
- 但模型最终却主要依赖一些不重要的侧变量，或者把注意力放在事故发生前的平稳时段
- 那么即使它某次预测数值没错，这个推理过程也不应被视为“可安全信任”

TRACE-Agent 会把这类情况识别为：

- **空间证据错位**：关注了错误变量
- **时间证据错位**：关注了错误时段
- **双重逻辑断裂**：变量和时序都不对

---

## 一句话理解 TRACE-Agent

TRACE-Agent 不是“再做一个模型”，而是给现有模型加上一层 **证据审计与安全门控**。

你可以把它理解成：

> **一个会问“你为什么这么判断”的核安全 AI 监督员。**

---

## 系统架构

```mermaid
flowchart LR
    A["多变量传感器序列<br/>Pressure / Temperature / Flow / Void"] --> B["Layer 1: 感知层<br/>Transformer Encoder-Decoder<br/>MC Dropout 不确定性"]
    B --> C["Layer 2: 证据重建层<br/>特征重要性<br/>Attention 提取<br/>可视化导出"]
    C --> D["Layer 3: 仲裁层<br/>空间一致性：变量是否对<br/>时间一致性：时段是否对"]
    D --> E["Layer 4: 综合层<br/>LLM 解读图表<br/>生成 Markdown / LaTeX / PDF 报告"]
    D --> F["Strong<br/>证据与机理一致<br/>允许自动分析"]
    D --> G["Weak<br/>出现逻辑断裂<br/>进入人工核验"]
```

---

## 从输入到输出：一次完整流程

核心调度入口在 [run_trace_agent.py](run_trace_agent.py) 和 [src/orchestrator.py](src/orchestrator.py)。

完整流程如下：

### 1. 读取数据与知识库

- 从 `Data/simulate/` 读取 SBLOCA 仿真 CSV
- 从 [`config/knowledge_base.json`](config/knowledge_base.json) 读取关键变量、物理规则和仲裁参数

知识库中定义了例如：

- 哪些变量是 primary critical variables
- SBLOCA 的关键瞬态通常出现在序列最后 `10%`
- 压力应下降，堆芯出口温度应上升，空泡率应增加

### 2. 模型预测

Transformer 接收过去 `512` 个时间步的多变量序列，预测未来 `256` 个时间步。  
同时用 MC Dropout 重复采样多次，估计预测不确定性。

这一步回答的是：

- **模型认为接下来会发生什么？**
- **它对自己的预测有多确定？**

### 3. 提取证据

系统随后提取两类关键证据：

- **特征证据**：哪些传感器变量对模型当前判断最重要
- **时序证据**：模型把注意力放在了哪些时间位置

这一步回答的是：

- **模型看了什么？**
- **模型在什么时候看？**

### 4. 证据与知识仲裁

TRACE-Agent 不会直接把解释图当“展示材料”，而是把它们拿去做计算。

它会问：

- 重要变量是否落在知识库规定的关键变量集合内？
- 注意力峰值是否集中在事故真正发生的关键瞬态窗口？
- 如果不一致，是偏变量、偏时间，还是两者都偏？

### 5. 生成审计结论

最后生成：

- `STRONG`：证据链与领域机理基本一致
- `WEAK`：证据链存在逻辑断裂，需要人工验证

并输出：

- 原始证据 JSON
- SHAP/Attention 图
- 可解释性报告
- 完整 trace object

---

## 一个具体例子

假设某个样本中：

- 压力在后段快速下降
- 堆芯出口温度开始上升
- 冷却剂流量同步变化

理想情况下，TRACE-Agent 希望看到：

- 特征重要性中出现 `p054060000`、`p160010000`、`httemp026000717`
- 注意力集中在序列末端瞬态窗口

如果系统得到的结果是：

- Top features 主要是核心变量
- Attention peaks 集中在最后 `10%`
- 不确定性不高

则仲裁层通常会输出：

- `S_spatial` 高
- `S_temporal` 高
- `S_t` 超过阈值
- 决策为 `STRONG`

反过来，如果结果变成：

- Top features 主要是非关键变量
- Attention 主要集中在平稳前段

那么即使预测数值还不错，TRACE-Agent 仍可能给出：

- `WEAK`
- `logic_fracture = spatial_fracture_only / temporal_fracture_only / dual_dimension_fracture`

这正是本项目最重要的理念：

> **“预测正确” 不等于 “推理可靠”。**

---

## 核心能力

### 1. 证据驱动的可解释性

项目不是仅仅画图，而是把解释结果结构化为证据对象：

- `shap_analysis`
- `attention_analysis`
- `model_uncertainty`
- `visualizations`

### 2. 空间-时间双重仲裁

仲裁层不只看变量，还看时间：

- **空间一致性**：模型是否抓住了应该关注的物理变量
- **时间一致性**：模型是否把注意力放在真正关键的事故阶段

### 3. 不确定性约束

如果 MC Dropout 估计的预测波动过高，系统即使在解释层面还可以，也可能触发保守降级。

### 4. 报告自动生成

生成面向研究/交付的可审计文档，而不是仅输出一个分数。

---

## 项目结构

```text
TRACE-Agent/
├─ config/
│  └─ knowledge_base.json         # 核安全规则、关键变量、仲裁阈值
├─ src/
│  ├─ model.py                    # Transformer 模型与 MC Dropout 推理
│  ├─ data_engine.py              # 数据读取、特征筛选、标准化、滑窗
│  ├─ interpreter.py              # 特征重要性 + Attention 提取 + 可视化
│  ├─ arbitrator.py               # 空间/时间一致性评分与逻辑断裂检测
│  ├─ report_generator.py         # 报告拼装
│  ├─ llm_client.py               # Azure OpenAI / Zhipu 接口
│  ├─ orchestrator.py             # 全流程调度入口
│  ├─ ablation_runner.py          # 消融实验
│  ├─ expert_evaluator.py         # LLM-as-a-Judge 评审
│  └─ agents/vis_agents.py        # 图表解读代理
├─ run_trace_agent.py             # CLI 入口
├─ tests/
│  └─ test_arbitration.py         # 仲裁测试（当前与主实现略有脱节）
└─ README.md
```

---

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 单样本分析

```bash
python run_trace_agent.py --mode single
```

### 批量分析

```bash
python run_trace_agent.py --mode batch --num-samples 10
```

### 自定义 Trace ID

```bash
python run_trace_agent.py --mode single --trace-id sbloca_case_001
```

---

## 运行后会得到什么

典型输出目录：

```text
output/
├─ evidence/    # 原始证据 JSON
├─ figures/     # SHAP 条形图、Attention 热图
├─ report/      # Markdown / LaTeX / PDF 报告
└─ traces/      # 完整 trace 对象
```

例如：

- `output/evidence/raw_evidence_sbloca_case_001.json`
- `output/figures/shap_importance_sbloca_case_001.svg`
- `output/figures/attention_heatmap_sbloca_case_001.svg`
- `output/report/interpretability_report_sbloca_case_001.md`
- `output/traces/trace_object_sbloca_case_001.json`

---

## 方法细节

## 1. 模型做的到底是什么

当前实现中的模型位于 [src/model.py](src/model.py)。

它不是一个简单分类器，而是一个 **条件时序预测模型**：

- 输入：过去 `512` 个时间步的多变量传感器序列
- 条件：泄漏等级 `leak_label`
- 输出：未来 `256` 个时间步的多变量预测

模型结构为：

- Leak size embedding
- 输入线性投影
- Learnable positional encoding
- Transformer Encoder
- Transformer Decoder
- 输出线性映射

这意味着 TRACE-Agent 的关注点不是“只给一个标签”，而是：

> 在给定泄漏条件下，模型如何理解整个瞬态演化过程。

---

## 2. Attention 是怎么提取的

Attention 提取逻辑主要在：

- [src/model.py](src/model.py)
- [src/interpreter.py](src/interpreter.py)

### 当前实现做法

当前代码并没有在训练阶段显式暴露每一层的注意力矩阵。  
因此项目采用了一种 **运行时提取** 的策略：

1. 选定 encoder 的目标层，默认最后一层
2. 临时 hook 到 `self_attn`
3. 通过 monkey patch 让该层在前向时返回 `attn_weights`
4. 收集 `(B, H, T, T)` 形式的注意力矩阵
5. 在解释阶段对 batch/head 维度做平均，得到时间-时间关系图

### 为什么要这样提取

原因很现实：

- PyTorch 标准 `TransformerEncoderLayer` 默认不会把注意力权重直接暴露给上层 pipeline
- 项目希望在**不大改主模型训练代码**的情况下补上解释能力
- 因此采用运行时“插针”的方式，比重写整个模型更省改动

### 提取出来的 Attention 具体表达什么

在这个项目里，最终会统计：

- 哪些时间步接收到了最多注意力
- 注意力峰值是否落在事故瞬态窗口
- 注意力分布是否集中，还是过于分散

也就是说，它主要回答：

> **模型在时间维度上把“证据焦点”放在哪里。**

### 这类方法的局限

需要明确一点：

- Attention 并不天然等于因果解释
- 它更接近“模型内部关注模式”
- 能说明模型“看向哪里”，但不能单独证明“为什么这样决策”

所以本项目没有把 Attention 单独当结论，而是把它放到仲裁层，与知识库规则一起使用。

---

## 3. SHAP 原理是什么

从理论上说，SHAP 来自 **Shapley Value**，源自合作博弈论。

它的基本思想是：

> 把一个预测结果看作多个特征共同“合作”形成的结果，然后衡量每个特征对最终输出贡献了多少。

如果把模型输出想象成一个团队项目：

- 某个特征单独出现时贡献多少
- 它和其他特征组合时又贡献多少
- 在所有组合里平均下来，它应得多少“贡献分”

这就是 Shapley Value 的直观含义。

因此 SHAP 的优势在于：

- 解释有较好的理论基础
- 结果具备加和性
- 比简单梯度更容易和“贡献”这个概念对齐

---

## 4. 这个项目里“SHAP”实际是怎么做的

这一点非常重要。

虽然 README 和输出字段沿用了 `shap_analysis` 命名，但**当前实现并不是严格意义上的标准 SHAP**。  
在 [src/interpreter.py](src/interpreter.py) 中，当前项目实际采用的是：

- 对输入开梯度
- 通过 encoder 前向
- 对内部表征求一个标量目标
- 反向传播
- 用 `Gradient × Input` 近似特征重要性

这是一种：

> **SHAP 风格的替代性归因近似**，而不是精确的 Shapley Value 求解。

### 为什么当前实现没有直接跑标准 SHAP

主要是工程成本与兼容性问题：

- 多变量时序 Transformer 做 Kernel SHAP 代价非常高
- Deep SHAP / Gradient SHAP 需要更细致的模型与背景分布设计
- 项目希望先得到稳定、可运行、可大规模处理的归因信号

因此当前版本选择了一个更务实的折中：

- 保留 SHAP 式“特征贡献”叙事
- 实现层面先用 PyTorch 原生梯度法近似

如果你要做论文或正式方法学表述，建议把这里明确写成：

> **gradient-based feature attribution used as a SHAP-style surrogate explanation**

这样会比直接宣称“我们做了 SHAP”更严谨。

---

## 5. 它具体关注了什么信息

在当前项目中，特征归因主要关注的是：

- 哪些物理传感器变量对当前样本的内部表征最敏感
- 哪些变量与 SBLOCA 关键机理最相关
- Top-K 变量是否落入知识库的关键变量集合

知识库里重点关注的变量包括：

- `httemp026000717`：堆芯出口温度
- `p054060000`：稳压器压力
- `p160010000`：主回路压力
- `mflowj118010000`：主回路流量
- `voidg026050000`：空泡率

因此 TRACE-Agent 真正关心的不是“哪个特征在数学上最大”，而是：

> **最大的重要性是否落在物理上应该重要的变量上。**

---

## 6. 为什么不用 LIME

LIME 的核心思路是：

- 在当前样本附近做局部扰动
- 用一个简单代理模型拟合黑盒模型的局部行为
- 用代理模型的系数来解释当前预测

LIME 的优点：

- 通用
- 易理解
- 对很多表格问题足够好用

但在本项目场景下，LIME 有几个明显问题：

### 1. 时序结构容易被破坏

SBLOCA 是多变量、强时序耦合的动态过程。  
LIME 如果直接对输入做随机扰动，很容易生成 **物理上不合理** 的样本。

例如：

- 压力突然上升但温度不变
- 瞬态只扰动单个时刻，破坏连续性
- 变量间耦合关系被打断

这类“假邻域”会导致代理模型学到并不可信的局部解释。

### 2. 局部线性假设过强

Transformer 对复杂时序的响应通常是强非线性的。  
LIME 用一个线性或低复杂度代理模型近似，往往会丢掉关键交互关系。

### 3. 结果稳定性通常不如 SHAP 系方法

LIME 对扰动采样方式、核宽度、特征编码方式比较敏感。  
在安全关键场景中，这种解释波动会成为问题。

### 4. 很难自然接上“知识仲裁”

TRACE-Agent 后续要把解释结果和知识库关键变量做集合比对。  
SHAP 风格的“特征贡献排名”更自然，LIME 的局部代理解释则不如前者稳定统一。

---

## 7. SHAP 与 LIME 的区别

| 维度 | SHAP | LIME |
|---|---|---|
| 理论基础 | Shapley Value，博弈论 | 局部代理模型 |
| 解释含义 | 特征贡献分配 | 样本附近局部近似 |
| 一致性 | 更强 | 依赖采样与拟合 |
| 时序任务适配 | 可做，但代价较高 | 容易破坏时序结构 |
| 结果稳定性 | 通常更好 | 通常更敏感 |
| 适合本项目 | 更适合做 Top-K 关键变量审计 | 不太适合做核安全证据仲裁 |

---

## 8. 还有什么更好的方法

如果你想把 TRACE-Agent 做得更强，下面几类方法都值得考虑。

### A. Integrated Gradients

优点：

- 比普通 `Gradient × Input` 更稳定
- 有明确积分路径定义
- 对深度模型比较友好

适合做：

- 当前项目特征归因模块的直接升级版

### B. Gradient SHAP / Deep SHAP

优点：

- 更接近 SHAP 语义
- 兼顾深度模型可用性与理论合理性

适合做：

- 更正式的“SHAP 风格”解释替代方案

### C. Temporal Integrated Gradients

优点：

- 不只解释“哪个变量重要”
- 还能解释“哪个时间段的重要性最高”

适合做：

- 将空间与时间解释统一到一个归因框架里

### D. Attention Rollout / Attention Flow

优点：

- 比直接看单层单头 attention 更稳
- 能从多层角度分析信息传播路径

适合做：

- Attention 解释模块升级

### E. Counterfactual Explanation

优点：

- 能回答“把哪个变量/哪个时段改掉，结论会改变”
- 对操作建议更友好

适合做：

- 安全策略建议
- 人工核验辅助

### F. Concept Bottleneck / Physics-guided Intermediate Concepts

优点：

- 显式建模“压力下降”“温度上升”“空泡形成”等中间概念
- 解释更贴近领域语言

适合做：

- 做成真正面向核工程师的“概念级解释”

如果只选一个优先升级项，我建议：

1. 把当前 `Gradient × Input` 升级为 **Integrated Gradients / Gradient SHAP**
2. 把当前单层注意力提取升级为 **Attention Rollout**
3. 再加入 **counterfactual verification**

---

## 仲裁层：为什么这是项目最关键的部分

本项目最有辨识度的地方，不是画 SHAP 图，也不是调 LLM，而是：

> **把解释结果进一步转化成“可计算的安全仲裁信号”。**

当前仲裁指标大致包括：

### 空间一致性 `S_spatial`

判断模型 Top-K 重要变量与知识库关键变量集合的重合程度。

直觉上：

- 如果模型主要看的是稳压器压力、主回路压力、堆芯出口温度
- 那就说明它在空间上更接近事故机理

### 时间一致性 `S_temporal`

判断模型注意力峰值是否落入事故真实发生的关键时间窗。

直觉上：

- 如果事故真正关键阶段在序列后段
- 但模型注意力都停留在前面的平稳期
- 那就说明它时间上“看错地方了”

### 总评分 `S_t`

系统再根据权重合并两个维度，给出最终决策。

因此 TRACE-Agent 的逻辑不是：

> “先解释，再展示。”

而是：

> “先解释，再仲裁，再决定是否放行。”

---

## Q&A：方法与设计细节

### Q1：这个项目到底是分类还是预测？

从当前代码实现看，它更接近 **条件多变量时序预测**。  
模型输入过去窗口，输出未来窗口，并在此基础上做解释和仲裁。  
README 中一些 “classification” 的表述属于历史文档遗留，不完全等同于当前实现。

### Q2：为什么 Attention 可以拿来做时间一致性检查？

因为它至少提供了一个“模型在什么时间位置分配关注”的内部信号。  
虽然 Attention 不等于因果，但在这里它不是单独定罪，而是作为仲裁证据的一部分，与知识库规则共同使用。

### Q3：为什么不直接把 Attention 当解释结论？

因为 Attention 只能说明“关注模式”，不能单独证明“决策贡献”。  
因此 TRACE-Agent 才会同时引入特征归因与知识仲裁。

### Q4：当前实现里为什么还保留 `shap_analysis` 这个命名？

因为这个模块在设计意图上对应的是“特征贡献解释”，但当前具体实现采用了梯度法近似。  
如果追求方法学严谨，后续建议把命名进一步区分为：

- `feature_attribution`
- `gradient_shap_style_attribution`

### Q5：为什么不用更标准的 SHAP？

因为多变量长序列 Transformer 的标准 SHAP 计算成本很高，工程上不够轻。  
当前版本优先保证流程可运行、可扩展、可批量分析。

### Q6：LIME 最大的问题是什么？

不是它“差”，而是它在这个任务上不合适。  
SBLOCA 属于强物理耦合的时序问题，LIME 的局部扰动容易生成不物理的邻域样本，导致解释不稳定。

### Q7：当前 Attention 提取方式安全吗？

它在工程上是可用的，但不是最优雅的方案。  
当前实现采用运行时 hook + monkey patch，优点是改动小，缺点是依赖框架内部实现。  
如果要长期维护，建议把模型改造成原生可返回 attention 的结构。

### Q8：TRACE-Agent 最终相信的是什么？

不是单一预测值，而是：

- 预测结果
- 不确定性
- 变量证据
- 时间证据
- 与领域知识的一致性

它相信的是 **“被审计过的推理链”**。

### Q9：如果模型数值结果很好，但被判为 WEAK，是否太保守？

在核安全场景里，这种保守是设计目标，不是缺陷。  
TRACE-Agent 的价值恰恰在于：即便结果看上去对，也要避免“理由错但侥幸答对”的危险情况。

### Q10：如果我要把这个项目写成论文，方法描述上最该注意什么？

最该注意三点：

1. 区分“设计目标中的 SHAP”与“当前实现中的 gradient-based surrogate attribution”
2. 说明 Attention 作为仲裁证据，而非充分解释
3. 明确项目核心贡献在于 **evidence-to-knowledge arbitration**，而不是单独某一种解释算法

---

## 当前实现的几个已知边界

为了方便研究和维护，下面把几个关键边界明确写出来：

### 1. 当前“SHAP”更接近梯度归因近似

适合做工程原型与证据排序，但不应过度宣称为精确 Shapley 解释。

### 2. Attention 是内部证据，不是因果证明

它适合做时间一致性检查，但不应孤立使用。

### 3. 部分测试文件与当前主实现存在版本错位

仓库里一些测试脚本沿用了早期类名，后续建议统一整理。

### 4. 报告层偏研究展示，不是严格生产系统

LLM 与 PDF 流程适合做展示、评审、论文交付，但在工程产品化前仍需做更强健的依赖治理与异常控制。

---

## 适合谁使用

这个项目适合：

- 想研究 **安全关键 AI 可解释性** 的研究者
- 想做 **XAI + 规则审计 + LLM 报告** 结合的工程原型
- 想在核电、工业控制、异常诊断等场景中探索 **“结果可信” 与 “推理可信”** 区别的人

---

## 引用

如果你在研究中使用本项目，建议引用为软件或方法原型，并在方法描述中明确当前解释模块的具体实现方式。

```bibtex
@software{trace_agent_2026,
  title={TRACE-Agent: 面向核安全 AI 的证据驱动可解释性审计框架},
  author={TreeEast1},
  year={2026},
  url={https://github.com/TreeEast1/Trace-Agent}
}
```

---

## 总结

TRACE-Agent 的核心不是“让模型更会预测”，而是：

> **让模型在高风险场景中，必须拿出与领域知识一致的证据，才值得被信任。**

如果你只记住一句话，那就是：

> **在核安全里，可靠的 AI 不只是性能高，而是推理链必须可审计、可质疑、可降级。**
