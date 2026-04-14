# TRACE-Agent: Evidence-Driven Interpretability for Nuclear Safety AI

**T**ransformer-based **R**easoning with **A**rbitrated **C**ognitive **E**vidence

A four-layer interpretability framework for safety-critical AI in nuclear power plant SBLOCA (Small Break Loss of Coolant Accident) detection.

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  Layer 1: PERCEPTION                                        │
│  Transformer Encoder-Decoder + MC Dropout                   │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│  Layer 2: RECONSTRUCTION                                    │
│  SHAP Analysis + Attention Extraction + SCI Visualization   │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│  Layer 3: ARBITRATION                                       │
│  Spatio-Temporal Consistency Validation                     │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│  Layer 4: SYNTHESIS                                         │
│  Multi-Agent Report Generation (LLM-Enhanced)               │
└─────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Or use installation script
bash install.sh

# Verify installation
python test_system.py

# Test attention extraction (NEW!)
python test_attention.py
```

### Run Single Analysis

```bash
python run_trace_agent.py --mode single
```

### Run Batch Analysis

```bash
python run_trace_agent.py --mode batch --num-samples 10
```

---

## 📊 Key Features

### 1. **Dual-Dimension Arbitration**
- **Spatial Consistency**: SHAP features vs domain knowledge (Jaccard similarity)
- **Temporal Consistency**: Attention focus vs SBLOCA transient window
- **Logic Fracture Detection**: Identifies spatial/temporal/dual-dimension conflicts

### 2. **SCI-Level Visualization**
- Nature/Science journal quality figures (300 DPI, SVG format)
- SHAP feature importance bar charts
- Transformer attention heatmaps
- Professional color schemes and typography

### 3. **LLM-Enhanced Interpretation**
- **Azure OpenAI (GPT-5.2)**: Text generation and reasoning
- **Zhipu GLM-4.1V-Thinking-Flash**: Vision-based figure interpretation
- Academic-quality natural language explanations

### 4. **Comprehensive Reporting**
- **Module 1**: Model trustworthiness assessment (Strong/Weak decision)
- **Module 2**: Explainability visualization with professional interpretation
- **Module 3**: End-to-end reasoning chain analysis
- **Module 4**: Safety conclusion and operational recommendations
- **Formats**: Markdown, LaTeX, PDF (via pandoc)

---

## 📁 Project Structure

```
TRACE-Agent/
├── config/
│   └── knowledge_base.json          # Domain knowledge & physical rules
├── Data/
│   └── simulate/                    # SBLOCA simulation data
├── logs/
│   └── best_model.pth               # Trained Transformer model
├── output/
│   ├── figures/                     # SCI-level visualizations
│   ├── evidence/                    # Raw evidence JSON files
│   ├── report/                      # Generated reports (MD/LaTeX/PDF)
│   └── traces/                      # Complete trace objects
├── src/
│   ├── model.py                     # Transformer architecture
│   ├── data_engine.py               # Data loading & preprocessing
│   ├── interpreter.py               # InterpreterAgent (SHAP + Attention)
│   ├── arbitrator.py                # ArbitratorAgent (Spatio-temporal validation)
│   ├── llm_client.py                # LLM integration (Azure + Zhipu)
│   ├── report_generator.py          # Report generation module
│   ├── orchestrator.py              # OrchestratorAgent (main pipeline)
│   └── agents/
│       └── vis_agents.py            # SHAP/Attention visualization agents
├── run_trace_agent.py               # Main entry point
├── requirements.txt                 # Python dependencies
└── README.md                        # This file
```

---

## 🔬 Technical Details

### Model Architecture
- **Type**: Transformer Encoder-Decoder
- **Input**: 512 timesteps × 7 features (SBLOCA sensor data)
- **Output**: 256-step future prediction
- **Uncertainty**: Monte Carlo Dropout (20 samples)
- **Parameters**: d_model=128, nhead=8, num_layers=3

### Arbitration Algorithm

**Spatial Consistency (S_spatial)**:
```
S_spatial = 0.7 × Jaccard(SHAP_features, KB_critical_vars)
          + 0.3 × Primary_match_ratio
```

**Temporal Consistency (S_temporal)**:
```
S_temporal = 0.5 × Overlap(Attention_peaks, Transient_window)
           + 0.5 × Recency_score
```

**Overall Score**:
```
S_t = 0.7 × S_spatial + 0.3 × S_temporal
```

**Decision**:
- `S_t ≥ 0.5` → **STRONG** (Autonomous operation approved)
- `S_t < 0.5` → **WEAK** (Human verification required)

### Knowledge Base Rules

**RULE_01**: Pressure drop trend (monotonic decrease)
**RULE_02**: Transient time window (last 10% of sequence)
**RULE_03**: Core temperature rise (ΔT > 50K)
**RULE_04**: Void formation correlation

---

## 📖 Usage Examples

### Example 1: Single Sample with Custom Trace ID

```bash
python run_trace_agent.py \
    --mode single \
    --trace-id "sbloca_test_001" \
    --dataset-split val
```

**Output**:
- `output/figures/shap_importance_sbloca_test_001.svg`
- `output/figures/attention_heatmap_sbloca_test_001.svg`
- `output/report/interpretability_report_sbloca_test_001.md`
- `output/traces/trace_object_sbloca_test_001.json`

### Example 2: Batch Analysis

```bash
python run_trace_agent.py \
    --mode batch \
    --num-samples 20 \
    --dataset-split val
```

**Output**: 20 complete reports with summary statistics

### Example 3: Custom Model and Knowledge Base

```bash
python run_trace_agent.py \
    --mode single \
    --model-path logs/custom_model.pth \
    --knowledge-base config/custom_kb.json \
    --output-dir output_custom
```

---

## 🧪 Testing

```bash
# Run unit tests
pytest tests/

# Test arbitration logic
python tests/test_arbitration.py

# Verify LLM integration
python -c "from src.llm_client import get_llm_client; client = get_llm_client(); print(client.generate_text('Test'))"
```

---

## 📊 Output Formats

### 1. Raw Evidence JSON
```json
{
  "trace_id": "abc123",
  "shap_analysis": {
    "top_k_features": ["httemp026000717", "p054060000", ...],
    "top_k_values": [0.234, 0.189, ...]
  },
  "attention_analysis": {...},
  "model_uncertainty": {...},
  "visualizations": {...}
}
```

### 2. Arbitration Result JSON
```json
{
  "decision": "STRONG",
  "mode": "Strong",
  "scores": {
    "S_spatial": 0.78,
    "S_temporal": 0.65,
    "S_t": 0.74
  },
  "logic_fracture": {
    "detected": false,
    "type": "none"
  }
}
```

### 3. Complete Report (Markdown)
- Module 1: Trustworthiness assessment
- Module 2: Visualization interpretation
- Module 3: End-to-end explainability
- Module 4: Safety conclusion

---

## 🔧 Configuration

### LLM API Keys

Edit `src/llm_client.py` or set environment variables:

```python
# Azure OpenAI
AZURE_ENDPOINT = "https://your-endpoint.openai.azure.com/"
AZURE_API_KEY = "your-api-key"
AZURE_MODEL = "gpt-5.2"

# Zhipu AI
ZHIPU_API_KEY = "your-api-key"
ZHIPU_MODEL = "glm-4.1v-thinking-flashx"
```

### Knowledge Base Customization

Edit `config/knowledge_base.json`:

```json
{
  "critical_variables": {
    "primary": ["var1", "var2"],
    "secondary": ["var3", "var4"]
  },
  "physical_rules": [...],
  "arbitration_params": {
    "spatial_weight": 0.7,
    "temporal_weight": 0.3,
    "total_threshold": 0.5
  }
}
```

---

## 📈 Performance

**Typical Execution Time** (RTX 5090):
- Perception: ~2s
- Reconstruction: ~5s
- Arbitration: <1s
- Synthesis: ~10s (LLM calls)
- **Total**: ~18s per sample

**Batch Processing**: ~20 samples/minute

---

## 🛡️ Safety Compliance

TRACE-Agent is designed for safety-critical applications:

✅ **Explainability**: SHAP + Attention + Domain validation
✅ **Uncertainty Quantification**: MC Dropout
✅ **Human-in-the-Loop**: Weak mode triggers HVP
✅ **Audit Trail**: Complete trace objects saved
✅ **Domain Alignment**: Physics-based arbitration

---

## 📚 Citation

If you use TRACE-Agent in your research, please cite:

```bibtex
@software{trace_agent_2026,
  title={TRACE-Agent: Evidence-Driven Interpretability for Nuclear Safety AI},
  author={Your Name},
  year={2026},
  url={https://github.com/yourusername/TRACE-Agent}
}
```

---

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

---

## 📄 License

MIT License - See LICENSE file for details

---

## 🙏 Acknowledgments

- SHAP library for explainability
- PyTorch for deep learning
- Azure OpenAI and Zhipu AI for LLM capabilities
- Nuclear safety domain experts for knowledge base validation

---

## 📞 Contact

For questions or support:
- GitHub Issues: [https://github.com/yourusername/TRACE-Agent/issues](https://github.com/yourusername/TRACE-Agent/issues)
- Email: your.email@example.com

---

**TRACE-Agent** - Making AI safe and interpretable for nuclear power applications.
