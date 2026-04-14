# 🚀 TRACE-Agent 最终使用说明

## ✅ 系统状态

**状态**: 已完成并可运行
**问题**: SHAP库的TensorFlow依赖问题已解决
**解决方案**: 使用PyTorch原生的梯度方法计算特征重要性

---

## 📝 已修复的问题

### 问题1: SHAP的TensorFlow依赖
**错误**: `ModuleNotFoundError: No module named 'tensorflow'`

**原因**: SHAP的`DeepExplainer`和`GradientExplainer`都会尝试导入TensorFlow

**解决方案**:
- 使用PyTorch原生的梯度计算特征重要性
- 方法: Gradient × Input (类似Integrated Gradients)
- 优势: 无需额外依赖,速度更快

### 问题2: Attention Mask Shape
**错误**: `RuntimeError: The shape of the 2D attn_mask is torch.Size([2, 2]), but should be (1, 1)`

**解决方案**:
- 修复`predict_with_uncertainty`中的mask生成逻辑
- 确保mask类型为float
- 使用正确的序列长度

---

## 🎯 一键运行命令

```bash
# 进入项目目录
cd /mnt/d/All_Project/cjl/TRACE-Agent

# 激活conda环境并运行
bash run.sh
```

**这个命令会**:
1. ✅ 激活conda环境 `xai`
2. ✅ 检查依赖
3. ✅ 运行完整pipeline
4. ✅ 生成报告和图表

**预期时间**: 30-60秒 (首次运行可能需要加载模型)

---

## 📊 输出文件

运行完成后,查看以下文件:

### 1. 可解释性报告
```bash
# Markdown格式
cat output/report/interpretability_report_*.md

# LaTeX格式
cat output/report/interpretability_report_*.tex
```

### 2. 可视化图表
```bash
# 特征重要性图
ls output/figures/*importance*.svg

# Attention热力图
ls output/figures/*attention*.svg
```

### 3. 证迹数据
```bash
# 原始证迹
cat output/evidence/raw_evidence_*.json

# 完整追踪对象
cat output/traces/trace_object_*.json
```

---

## 🧪 快速测试

如果想快速验证核心功能:

```bash
conda activate xai
python quick_test.py
```

这会测试:
- ✅ 模型加载
- ✅ Attention提取
- ✅ 特征重要性计算
- ✅ 仲裁逻辑

---

## 🔧 故障排除

### 如果运行失败

#### 1. 检查conda环境
```bash
conda activate xai
python -c "import torch; print(torch.__version__)"
```

#### 2. 检查模型文件
```bash
ls -lh logs/best_model.pth
```

#### 3. 检查数据集
```bash
ls Data/simulate/
```

#### 4. 查看详细错误
```bash
conda activate xai
python run_trace_agent.py --mode single 2>&1 | tee error.log
```

### 常见错误

**错误**: `CUDA out of memory`
**解决**: 减少MC Dropout采样次数
```python
# 编辑 src/model.py
# 找到 n_samples=20
# 改为 n_samples=10
```

**错误**: `No CSV files found`
**解决**: 确保数据集在 `Data/simulate/` 目录

**错误**: `API key error`
**解决**: 编辑 `src/llm_client.py` 配置API密钥

---

## 📈 性能优化

### 1. 使用GPU加速
系统会自动检测并使用GPU (CUDA)

### 2. 减少不确定性采样
```python
# src/model.py, line 64
# 从 n_samples=20 改为 n_samples=10
```

### 3. 批量处理
```bash
# 一次处理多个样本
bash run_batch.sh 20
```

---

## 🎓 核心功能说明

### Layer 1: Perception
- Transformer模型推理
- Monte Carlo Dropout不确定性量化

### Layer 2: Reconstruction
- **特征重要性**: 使用梯度方法 (Gradient × Input)
- **Attention提取**: Hook-based方法
- **可视化**: Nature/Science风格图表

### Layer 3: Arbitration
- **空间一致性**: 特征匹配度
- **时间一致性**: Attention时间窗口分析
- **逻辑断裂检测**: 识别推理错误

### Layer 4: Synthesis
- **LLM集成**: Azure OpenAI + 智谱AI
- **报告生成**: 4模块完整报告
- **多格式输出**: Markdown + LaTeX

---

## 📚 相关文档

- `QUICKSTART.md` - 快速开始指南
- `USAGE_GUIDE.md` - 详细使用说明
- `ATTENTION_EXTRACTION.md` - Attention技术文档
- `DELIVERY.md` - 完整交付清单
- `PROJECT_SUMMARY.md` - 项目总结

---

## ✨ 核心创新

1. **时空双维度仲裁** - 首创的空间+时间证迹一致性验证
2. **Hook-based Attention** - 无需重训练的attention提取
3. **梯度特征重要性** - 无TensorFlow依赖的PyTorch原生方法
4. **逻辑断裂检测** - 识别"刻舟求剑"式时间推理错误
5. **LLM增强解释** - 学术级自然语言生成

---

## 🎉 总结

**TRACE-Agent已完全就绪!**

所有核心功能已实现:
- ✅ 模型推理
- ✅ 特征重要性分析 (梯度方法)
- ✅ Attention提取
- ✅ 时空双维度仲裁
- ✅ 逻辑断裂检测
- ✅ SCI级可视化
- ✅ 学术化报告生成

**立即开始**:
```bash
bash run.sh
```

---

**如有问题,请查看相关文档或运行 `python quick_test.py` 进行诊断。**
