# TRACE-Agent 使用指南

## 快速开始

### 1. 安装依赖

```bash
# 方式1: 使用安装脚本
bash install.sh

# 方式2: 手动安装
pip install -r requirements.txt
```

### 2. 验证系统

```bash
python test_system.py
```

预期输出:
```
✓ PASS: Knowledge Base
✓ PASS: Arbitrator
✓ PASS: LLM Client
✓ PASS: Output Directories
Results: 7/7 tests passed
```

### 3. 运行单样本分析

```bash
python run_trace_agent.py --mode single
```

### 4. 运行批量分析

```bash
python run_trace_agent.py --mode batch --num-samples 10
```

---

## 系统架构详解

### 四层架构

```
Layer 1: PERCEPTION (感知层)
  ├─ 输入: 512时间步 × 7特征的时序数据
  ├─ 模型: Transformer Encoder-Decoder
  ├─ 不确定性: Monte Carlo Dropout (20次采样)
  └─ 输出: 256步预测 + 不确定性估计

Layer 2: RECONSTRUCTION (证迹提取层)
  ├─ SHAP分析: 特征重要性归因
  ├─ Attention提取: 时间步注意力权重
  ├─ SCI级可视化: Nature/Science风格图表
  └─ 输出: Raw_Evidence.json + 高质量图表

Layer 3: ARBITRATION (认知仲裁层)
  ├─ 空间一致性: SHAP特征 vs 知识库关键变量
  ├─ 时间一致性: Attention焦点 vs SBLOCA瞬态窗口
  ├─ 逻辑断裂检测: 空间/时间/双维度冲突识别
  └─ 输出: Strong/Weak决策 + 详细推理

Layer 4: SYNTHESIS (报告合成层)
  ├─ 多Agent编排: SHAP/Attention可视化Agent
  ├─ LLM增强解释: GPT-5.2 + GLM-4.1V
  ├─ 学术级报告: Markdown/LaTeX/PDF
  └─ 输出: 完整可解释性文档
```

---

## 核心概念

### 1. 时空双维度仲裁

**空间维度 (S_spatial)**:
- 评估模型关注的特征是否与核电物理规则一致
- 计算方法: Jaccard相似度 + 主要变量匹配率
- 阈值: ≥ 0.5 为合格

**时间维度 (S_temporal)**:
- 评估模型注意力是否聚焦在SBLOCA瞬态关键时间窗口
- 计算方法: 时间窗口重叠率 + 时间新近性评分
- 阈值: ≥ 0.4 为合格

**综合评分 (S_t)**:
```
S_t = 0.7 × S_spatial + 0.3 × S_temporal
```

### 2. 逻辑断裂类型

| 类型 | 描述 | 示例 |
|------|------|------|
| **空间断裂** | 模型关注错误变量 | 忽略压力下降,关注无关参数 |
| **时间断裂** | 模型关注错误时间步 | "刻舟求剑"式关注平稳期而非瞬态期 |
| **双维度断裂** | 空间+时间均错误 | 既关注错误变量,又关注错误时间 |
| **不确定性驱动** | 模型预测不确定性过高 | σ > 0.3 |

### 3. Strong vs Weak 模式

**Strong 模式** (S_t ≥ 0.5):
- ✅ 证据与知识库高度一致
- ✅ 允许自动化操作
- ✅ 可用于实时监控
- ⚠️ 建议定期人工审计

**Weak 模式** (S_t < 0.5):
- ⚠️ 证据冲突或逻辑断裂
- ⚠️ 需要人工验证点 (HVP)
- ⚠️ 禁止自动化操作
- ⚠️ 必须人工审核后才能使用

---

## 输出文件说明

### 1. 证迹文件 (Evidence)

**路径**: `output/evidence/raw_evidence_<trace_id>.json`

**内容**:
```json
{
  "trace_id": "abc123",
  "shap_analysis": {
    "top_k_features": ["httemp026000717", "p054060000", ...],
    "top_k_values": [0.234, 0.189, ...]
  },
  "attention_analysis": {...},
  "model_uncertainty": {
    "mean": 0.0234,
    "std": 0.0156,
    "max": 0.0891
  },
  "visualizations": {
    "shap_figure": "output/figures/shap_importance_abc123.svg",
    "attention_figure": "output/figures/attention_heatmap_abc123.svg"
  }
}
```

### 2. 可视化图表 (Figures)

**SHAP特征重要性图**:
- 路径: `output/figures/shap_importance_<trace_id>.svg`
- 格式: SVG矢量图 (300 DPI)
- 风格: Nature期刊标准
- 内容: Top-K特征的SHAP值条形图

**Attention热力图**:
- 路径: `output/figures/attention_heatmap_<trace_id>.svg`
- 格式: SVG矢量图 (300 DPI)
- 风格: Science期刊标准
- 内容: 时间步×时间步的注意力权重矩阵

### 3. 可解释性报告 (Report)

**Markdown版本**:
- 路径: `output/report/interpretability_report_<trace_id>.md`
- 用途: 易读易编辑,适合快速查看

**LaTeX版本**:
- 路径: `output/report/interpretability_report_<trace_id>.tex`
- 用途: 可直接编译为论文格式

**报告结构**:
```
Module 1: 模型可信性判定
  ├─ 最终决策 (Strong/Weak)
  ├─ 评分明细 (S_spatial, S_temporal, S_t)
  ├─ 逻辑断裂分析
  └─ 操作建议

Module 2: 可解释性可视化与专业解读
  ├─ SHAP图表 + 学术化解释
  ├─ Attention图表 + 学术化解释
  └─ 领域专家分析

Module 3: 全链路模型可解释性总结
  ├─ 端到端推理链
  ├─ 关键发现
  └─ 核电安全合规性评估

Module 4: 工作流说明与安全结论
  ├─ 系统架构说明
  ├─ SBLOCA场景证迹完整性
  └─ 最终安全建议
```

### 4. 完整追踪对象 (Trace Object)

**路径**: `output/traces/trace_object_<trace_id>.json`

**内容**: 包含所有中间结果和元数据的完整日志

---

## 高级用法

### 1. 自定义知识库

编辑 `config/knowledge_base.json`:

```json
{
  "critical_variables": {
    "primary": ["your_var1", "your_var2"],
    "secondary": ["your_var3"]
  },
  "physical_rules": [
    {
      "id": "CUSTOM_RULE_01",
      "logic": "Your_Logic",
      "description": "Your rule description",
      "critical_sensor": "your_var1"
    }
  ],
  "arbitration_params": {
    "spatial_weight": 0.7,
    "temporal_weight": 0.3,
    "total_threshold": 0.5
  }
}
```

### 2. 调整仲裁参数

修改权重以适应不同场景:

```json
"arbitration_params": {
  "spatial_weight": 0.8,    // 更重视特征匹配
  "temporal_weight": 0.2,   // 降低时间一致性权重
  "total_threshold": 0.6    // 提高决策阈值
}
```

### 3. 批量分析并生成统计报告

```bash
python run_trace_agent.py --mode batch --num-samples 50 > batch_results.log
```

### 4. 使用自定义模型

```bash
python run_trace_agent.py \
    --mode single \
    --model-path logs/custom_model.pth \
    --knowledge-base config/custom_kb.json
```

---

## 常见问题

### Q1: 为什么Attention可视化显示"不可用"?

**A**: 当前PyTorch Transformer默认不返回attention权重。需要修改模型代码:

```python
# 在 src/model.py 中修改 TransformerEncoderLayer
encoder_layer = nn.TransformerEncoderLayer(
    ...,
    batch_first=True,
    norm_first=False
)
# 然后在forward中手动提取attention
```

**临时解决方案**: 系统会使用中性的时间一致性评分(0.5),不影响整体流程。

### Q2: LLM API调用失败怎么办?

**A**: 检查API密钥配置:

```python
# 编辑 src/llm_client.py
azure_api_key = "your-actual-key"
zhipu_api_key = "your-actual-key"
```

或设置环境变量:
```bash
export AZURE_OPENAI_KEY="your-key"
export ZHIPU_API_KEY="your-key"
```

### Q3: 如何提高Strong决策的比例?

**A**: 三种方法:

1. **优化模型训练**: 提高模型对关键特征的关注
2. **调整知识库**: 确保critical_variables与实际物理规律一致
3. **降低阈值**: 修改 `total_threshold` (谨慎使用)

### Q4: 报告生成很慢怎么办?

**A**: LLM调用是主要瓶颈。优化方法:

1. 使用更快的模型 (如GPT-4-turbo)
2. 减少temperature (提高确定性,减少token)
3. 批量处理时使用异步调用

### Q5: 如何集成到现有系统?

**A**: 使用OrchestratorAgent作为API:

```python
from src.orchestrator import OrchestratorAgent

orchestrator = OrchestratorAgent()
result = orchestrator.run_complete_pipeline(
    input_data=your_data,
    leak_label=your_label
)

# 获取决策
decision = result['pipeline_stages']['arbitration']['decision']
if decision == 'STRONG':
    # 自动化操作
    pass
else:
    # 触发人工审核
    pass
```

---

## 性能优化

### GPU加速

```python
# 自动检测GPU
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# 指定GPU
device = torch.device('cuda:1')  # 使用第二块GPU
```

### 批量推理

```python
# 使用更大的batch size
loader = load_dataset('val', batch_size=16)
```

### 并行处理

```python
# 多进程批量分析
from multiprocessing import Pool

def process_sample(sample_id):
    # 处理单个样本
    pass

with Pool(4) as p:
    results = p.map(process_sample, range(100))
```

---

## 引用

如果在研究中使用TRACE-Agent,请引用:

```bibtex
@software{trace_agent_2026,
  title={TRACE-Agent: Evidence-Driven Interpretability for Nuclear Safety AI},
  author={Your Name},
  year={2026},
  url={https://github.com/yourusername/TRACE-Agent}
}
```

---

## 技术支持

- GitHub Issues: 报告bug和功能请求
- Email: your.email@example.com
- 文档: 查看README.md获取更多信息

---

**TRACE-Agent** - 让核电AI安全可信,可解释可验证。
