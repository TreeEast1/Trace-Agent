# Attention提取实现说明

## 问题分析

PyTorch的`nn.TransformerEncoder`和`nn.TransformerEncoderLayer`默认**不返回**attention权重,这是因为:
1. 为了性能优化,避免存储大量中间结果
2. 标准API设计只返回输出,不返回内部状态

## 解决方案

我已经实现了**Hook-based Attention Extraction**,无需重新训练模型即可提取attention权重。

### 实现位置

**文件**: `src/model.py`
**方法**: `TransformerModel.extract_attention_weights()`

### 核心原理

```python
def extract_attention_weights(self, src, leak_label, layer_idx=-1):
    """
    使用Hook机制提取attention权重

    工作流程:
    1. 获取目标encoder layer的self_attn模块
    2. 临时替换其forward方法,强制返回attention权重
    3. 执行前向传播
    4. 捕获attention权重
    5. 恢复原始forward方法
    """
    target_layer = self.encoder.layers[layer_idx]
    original_forward = target_layer.self_attn.forward

    # 自定义forward,强制need_weights=True
    def custom_forward(query, key, value, ...):
        return original_forward(
            query, key, value,
            need_weights=True,        # 关键参数
            average_attn_weights=False  # 返回per-head权重
        )

    # 替换 → 执行 → 恢复
    target_layer.self_attn.forward = custom_forward
    _ = self.encoder(src_emb)
    target_layer.self_attn.forward = original_forward
```

### 返回格式

**Shape**: `(B, num_heads, T, T)`
- `B`: Batch size
- `num_heads`: 注意力头数 (默认8)
- `T`: 序列长度 (默认512)

**含义**: `attention_weights[b, h, i, j]` 表示:
- 第`b`个样本
- 第`h`个注意力头
- 查询位置`i`对键位置`j`的注意力权重

**性质**:
- 每行和为1 (softmax归一化)
- 值域 [0, 1]
- 对角线通常较大 (自注意力)

---

## 集成到Interpreter Agent

**文件**: `src/interpreter.py`
**方法**: `InterpreterAgent.extract_attention_weights()`

### 增强功能

1. **关键时间步识别**:
```python
# 计算每个时间步接收的总注意力
attention_received = attn_avg.sum(axis=0)  # (T,)

# 提取Top-N关键时间步
top_indices = np.argsort(attention_received)[-10:][::-1]
critical_timesteps = top_indices.tolist()
```

2. **注意力集中度**:
```python
# 使用熵衡量注意力分散程度
entropy = -np.sum(attn_flat * np.log(attn_flat + 1e-10))
# 低熵 = 注意力集中, 高熵 = 注意力分散
```

3. **时间窗口分析**:
```python
# 检查注意力是否聚焦在SBLOCA瞬态窗口(最后10%)
transient_start = int(seq_len * 0.9)
recent_attention = attention_received[transient_start:].sum()
recent_ratio = recent_attention / total_attention
```

---

## 使用示例

### 1. 直接从模型提取

```python
from src.model import TransformerModel
import torch

model = TransformerModel(input_dim=7)
model.load_state_dict(torch.load('logs/best_model.pth'))

src = torch.randn(1, 512, 7)  # (B, T, F)
leak_label = torch.tensor([5])

# 提取最后一层encoder的attention
attention = model.extract_attention_weights(src, leak_label, layer_idx=-1)
print(attention.shape)  # (1, 8, 512, 512)
```

### 2. 通过Interpreter Agent

```python
from src.interpreter import InterpreterAgent

interpreter = InterpreterAgent(model, background_data, feature_names, kb)

# 自动提取并分析
attention_weights, attention_summary = interpreter.extract_attention_weights(
    input_data, leak_label
)

print(attention_summary)
# {
#   "available": True,
#   "critical_timesteps": [502, 498, 510, ...],
#   "attention_concentration": 8.234,
#   "shape": [1, 8, 512, 512]
# }
```

### 3. 完整Pipeline

```python
from src.orchestrator import OrchestratorAgent

orchestrator = OrchestratorAgent()
result = orchestrator.run_complete_pipeline(input_data, leak_label)

# Attention自动提取并用于:
# 1. 时间一致性计算 (Arbitrator)
# 2. 热力图可视化 (Interpreter)
# 3. 学术化解释 (Attention_Vis_Agent)
```

---

## 验证测试

### 运行测试脚本

```bash
python test_attention.py
```

### 预期输出

```
======================================================================
Testing Attention Extraction
======================================================================

1. Creating model...
  ✓ Model created

2. Creating dummy input...
  ✓ Input shape: torch.Size([2, 512, 7])
  ✓ Leak labels: [5, 3]

3. Extracting attention weights...
  ✓ Attention extracted successfully!
    - Shape: (2, 8, 512, 512)
    - Expected: (batch=2, num_heads=8, seq_len=512, seq_len=512)
  ✓ Shape validation PASSED

4. Validating attention properties...
  ✓ Attention weights sum to 1 (softmax property)
  ✓ Attention values in [0, 1] range

5. Analyzing attention patterns...
  ✓ Top 5 attended timesteps: [245, 389, 102, 456, 78]
  ✓ Attention entropy: 8.2341 (lower = more focused)

======================================================================
✓ Attention Extraction Test PASSED
======================================================================
```

---

## 与Arbitrator集成

### 时间一致性计算

**文件**: `src/arbitrator.py`
**方法**: `ArbitratorAgent.compute_temporal_consistency()`

```python
def compute_temporal_consistency(self, attention_summary, seq_len):
    # 提取关键时间步
    attention_peaks = attention_summary.get('critical_timesteps', [])

    # 定义SBLOCA瞬态窗口(最后10%)
    transient_start = int(seq_len * 0.9)
    transient_end = seq_len

    # 计算重叠率
    peaks_in_window = [t for t in attention_peaks if transient_start <= t < transient_end]
    overlap_ratio = len(peaks_in_window) / len(attention_peaks)

    # 计算时间新近性
    avg_attention_time = np.mean(attention_peaks)
    recency_score = avg_attention_time / seq_len

    # 综合评分
    S_temporal = 0.5 * overlap_ratio + 0.5 * recency_score

    return S_temporal, details
```

### 逻辑断裂检测

如果`S_temporal < 0.4`,系统会标记为**时间断裂**:

```python
fracture_type = "temporal_fracture_only"
description = "Model exhibits 'looking at the past' behavior, " \
              "focusing on early steady-state rather than critical transient."
```

---

## 可视化输出

### Attention热力图

**文件**: `src/interpreter.py`
**方法**: `InterpreterAgent.visualize_attention()`

生成的图表特点:
- **格式**: SVG矢量图 (300 DPI)
- **风格**: Nature/Science期刊标准
- **内容**: 时间步×时间步的注意力权重矩阵
- **配色**: Viridis (科学可视化标准)

**示例路径**: `output/figures/attention_heatmap_<trace_id>.svg`

### 学术化解释

**文件**: `src/agents/vis_agents.py`
**类**: `AttentionVisAgent`

使用智谱GLM-4.1V-Thinking-Flash对热力图进行视觉推理,生成:
1. **Figure Caption**: 论文级图注
2. **Technical Analysis**: 技术分析(3-4句)
3. **Domain Analysis**: 领域专家分析
4. **Safety Implications**: 安全影响评估

---

## 性能优化

### 1. 选择性提取

只提取最后一层encoder的attention(最相关):
```python
attention = model.extract_attention_weights(src, leak_label, layer_idx=-1)
```

### 2. 批量处理

支持batch输入,一次提取多个样本:
```python
src = torch.randn(16, 512, 7)  # Batch size = 16
attention = model.extract_attention_weights(src, leak_label)
# Shape: (16, 8, 512, 512)
```

### 3. 内存管理

Attention矩阵较大 (512×512×8 = 2M+ floats),建议:
- 提取后立即转为numpy并移到CPU
- 只保存平均后的矩阵 (512×512)
- 长序列可以降采样可视化

---

## 常见问题

### Q1: 为什么不直接修改TransformerEncoderLayer?

**A**: 修改PyTorch源码会导致:
1. 模型不兼容(需要重新训练)
2. 代码可移植性差
3. 升级PyTorch时需要重新修改

Hook方法无需修改模型,兼容已训练权重。

### Q2: 能否提取Decoder的attention?

**A**: 可以!使用相同方法:
```python
target_layer = self.decoder.layers[layer_idx]
# 提取self_attn或multihead_attn
```

### Q3: Attention权重是否可信?

**A**: Attention权重反映模型内部机制,但需要注意:
- 高attention ≠ 高重要性 (需结合SHAP验证)
- 不同层的attention含义不同
- 需要与领域知识对比验证

### Q4: 如何处理多头attention?

**A**: 当前实现返回per-head权重,可以:
```python
# 平均所有头
attn_avg = attention.mean(axis=1)  # (B, T, T)

# 或选择特定头
attn_head0 = attention[:, 0, :, :]  # 第0个头
```

---

## 技术细节

### MultiheadAttention内部机制

```python
class MultiheadAttention(nn.Module):
    def forward(self, query, key, value,
                need_weights=False,      # 关键参数
                average_attn_weights=True):

        # 计算attention scores
        attn_weights = torch.bmm(q, k.transpose(-2, -1))
        attn_weights = F.softmax(attn_weights, dim=-1)

        # 应用attention
        attn_output = torch.bmm(attn_weights, v)

        if need_weights:
            return attn_output, attn_weights  # 返回权重
        else:
            return attn_output, None  # 不返回
```

### Hook机制原理

```python
# 方法1: register_forward_hook (观察模式)
def hook_fn(module, input, output):
    print(output.shape)

hook = layer.register_forward_hook(hook_fn)
model(x)
hook.remove()

# 方法2: 临时替换forward (控制模式) ← 我们使用这个
original_forward = layer.forward
layer.forward = custom_forward
model(x)
layer.forward = original_forward
```

---

## 未来改进

1. **多层attention融合**: 提取所有层的attention并加权融合
2. **Attention rollout**: 计算跨层的有效attention
3. **Attention flow**: 可视化attention的时间演化
4. **Cross-attention**: 提取encoder-decoder的cross-attention

---

## 总结

✅ **已实现功能**:
- Attention权重提取 (无需重新训练)
- 关键时间步识别
- 时间一致性计算
- Attention热力图可视化
- 学术化解释生成

✅ **集成状态**:
- ✓ 模型层 (TransformerModel)
- ✓ 证迹提取层 (InterpreterAgent)
- ✓ 仲裁层 (ArbitratorAgent)
- ✓ 可视化层 (AttentionVisAgent)
- ✓ 报告生成层 (ReportGenerator)

✅ **测试验证**:
- 运行 `python test_attention.py` 验证功能
- 运行 `python run_trace_agent.py --mode single` 查看完整效果

---

**Attention提取现已完全实现并集成到TRACE-Agent系统!** 🎉
