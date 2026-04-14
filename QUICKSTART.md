# 🚀 TRACE-Agent 快速运行指南

## 一键运行命令

### 方式1: 单样本分析 (推荐首次使用)

```bash
bash run.sh
```

**说明**:
- 自动激活conda环境 `xai`
- 自动检查并安装依赖
- 运行单个SBLOCA样本分析
- 生成完整的可解释性报告

**预期时间**: ~20-30秒

---

### 方式2: 批量分析

```bash
# 分析10个样本 (默认)
bash run_batch.sh

# 分析20个样本
bash run_batch.sh 20

# 分析50个样本
bash run_batch.sh 50
```

**说明**:
- 批量处理多个样本
- 生成统计摘要
- 适合模型性能评估

**预期时间**: ~2-3分钟/10样本

---

### 方式3: 系统测试

```bash
bash test.sh
```

**说明**:
- 验证所有模块功能
- 检查依赖安装
- 测试知识库加载
- 验证仲裁逻辑

**预期时间**: ~10秒

---

## 输出文件位置

运行完成后,查看以下目录:

### 📊 报告
```bash
# Markdown格式 (易读)
cat output/report/interpretability_report_*.md

# LaTeX格式 (论文用)
cat output/report/interpretability_report_*.tex
```

### 📈 可视化图表
```bash
# SHAP特征重要性图
ls output/figures/shap_importance_*.svg

# Attention热力图
ls output/figures/attention_heatmap_*.svg
```

### 📝 证迹数据
```bash
# 原始证迹
cat output/evidence/raw_evidence_*.json

# 完整追踪对象
cat output/traces/trace_object_*.json
```

---

## 常见问题

### Q1: conda环境不存在?

**解决方案**:
```bash
# 创建xai环境
conda create -n xai python=3.9 -y

# 激活环境
conda activate xai

# 安装依赖
pip install torch pandas scipy shap numpy matplotlib seaborn scikit-learn openai zhipuai pillow
```

### Q2: 依赖安装失败?

**解决方案**:
```bash
# 手动安装PyTorch (根据你的CUDA版本)
conda activate xai

# CPU版本
pip install torch torchvision torchaudio

# CUDA 11.8版本
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 安装其他依赖
pip install pandas scipy shap numpy matplotlib seaborn scikit-learn openai zhipuai pillow
```

### Q3: 模型文件不存在?

**错误信息**: `FileNotFoundError: logs/best_model.pth`

**解决方案**:
```bash
# 检查模型文件
ls logs/best_model.pth

# 如果不存在,需要先训练模型
bash train_gpu.sh
```

### Q4: 数据集不存在?

**错误信息**: `ValueError: No CSV files found in Data/simulate`

**解决方案**:
```bash
# 检查数据集
ls Data/simulate/

# 确保有csv_collected*文件夹
```

### Q5: LLM API调用失败?

**错误信息**: `LLM Error: ...`

**解决方案**:
```bash
# 编辑API密钥
nano src/llm_client.py

# 修改以下行:
# azure_api_key = "your-actual-key"
# zhipu_api_key = "your-actual-key"
```

---

## 高级用法

### 自定义参数运行

```bash
# 激活环境
conda activate xai

# 使用自定义参数
python run_trace_agent.py \
    --mode single \
    --model-path logs/best_model.pth \
    --knowledge-base config/knowledge_base.json \
    --output-dir output \
    --dataset-split val \
    --trace-id my_test_001
```

### 只测试Attention提取

```bash
conda activate xai
python test_attention.py
```

### 运行Attention演示

```bash
conda activate xai
python demo_attention.py
```

---

## 完整工作流示例

```bash
# 1. 激活环境
conda activate xai

# 2. 测试系统
bash test.sh

# 3. 运行单样本分析
bash run.sh

# 4. 查看报告
cat output/report/interpretability_report_*.md

# 5. 查看图表
ls output/figures/

# 6. 运行批量分析
bash run_batch.sh 20

# 7. 查看所有输出
tree output/
```

---

## 性能优化

### GPU加速

```bash
# 检查GPU
conda activate xai
python -c "import torch; print(torch.cuda.is_available())"

# 如果返回True,系统会自动使用GPU
```

### 并行处理

```bash
# 修改批量分析的batch size
# 编辑 run_trace_agent.py
# 找到 load_dataset('val', batch_size=1)
# 改为 load_dataset('val', batch_size=4)
```

---

## 输出示例

### 单样本分析输出

```
======================================================================
TRACE-Agent Pipeline Execution - Trace ID: abc123
======================================================================

[Layer 1: PERCEPTION] Running model inference...
  ✓ Prediction complete. Uncertainty: 0.0234

[Layer 2: RECONSTRUCTION] Extracting evidence...
  ✓ SHAP analysis complete. Top features: ['httemp026000717', 'p054060000', ...]
  ✓ Attention extraction: Available
  ✓ SHAP visualization saved: output/figures/shap_importance_abc123.svg
  ✓ Attention visualization saved: output/figures/attention_heatmap_abc123.svg
  ✓ Evidence extraction complete (5.23s)

[Layer 3: ARBITRATION] Validating evidence consistency...
  ✓ Spatial consistency: S_spatial = 0.780
  ✓ Temporal consistency: S_temporal = 0.650
  ✓ Overall score: S_t = 0.741
  ✓ Logic fracture: none (severity: low)
  ✓ Final decision: STRONG (Strong mode)
  ✓ Arbitration complete (0.45s)

[Layer 4: SYNTHESIS] Generating interpretations...
  ✓ SHAP interpretation generated
  ✓ Attention interpretation generated
  ✓ Interpretation generation complete (8.12s)

[REPORT GENERATION] Creating comprehensive report...
  ✓ Report generation complete
  → Markdown: output/report/interpretability_report_abc123.md
  → LaTeX: output/report/interpretability_report_abc123.tex

======================================================================
Pipeline Complete - Total Duration: 18.34s
======================================================================
```

### 批量分析输出

```
======================================================================
BATCH ANALYSIS SUMMARY
======================================================================
Total Samples: 20
STRONG Decisions: 14 (70.0%)
WEAK Decisions: 6 (30.0%)
Average S_t Score: 0.623
======================================================================
```

---

## 故障排除

### 脚本无法执行?

```bash
# 添加执行权限
chmod +x run.sh
chmod +x run_batch.sh
chmod +x test.sh
```

### Python找不到模块?

```bash
# 确保在正确的目录
cd /mnt/d/All_Project/cjl/TRACE-Agent

# 确保conda环境激活
conda activate xai

# 检查Python路径
which python
```

### 内存不足?

```bash
# 减少batch size
# 或减少MC Dropout采样次数
# 编辑 src/model.py
# 找到 n_samples=20
# 改为 n_samples=10
```

---

## 联系支持

如果遇到问题:
1. 查看 `USAGE_GUIDE.md` 详细文档
2. 查看 `ATTENTION_EXTRACTION.md` Attention相关问题
3. 查看 `PROJECT_SUMMARY.md` 系统架构
4. 运行 `bash test.sh` 诊断问题

---

**现在就开始使用吧!** 🚀

```bash
bash run.sh
```
