"""
LLM Client Module for TRACE-Agent
Integrates Azure OpenAI (gpt-5.2) and Zhipu GLM-4.1V-Thinking-Flash
"""
import os
import json
import base64
from typing import Dict, List, Optional, Union
from openai import AzureOpenAI
try:
    from zhipuai import ZhipuAI
except ImportError:
    print("Warning: zhipuai not installed. Install with: pip install zhipuai")
    ZhipuAI = None


class LLMOrchestrator:
    """Unified LLM client for text and vision tasks"""

    def __init__(
        self,
        azure_endpoint: Optional[str] = None,
        azure_api_key: Optional[str] = None,
        azure_model: str = "gpt-5.2",
        zhipu_api_key: Optional[str] = None,
        zhipu_model: str = "glm-4.1v-thinking-flashx"
    ):
        """
        Initialize LLM clients

        Args:
            azure_endpoint: Azure OpenAI endpoint URL
            azure_api_key: Azure OpenAI API key
            azure_model: Azure model deployment name
            zhipu_api_key: Zhipu AI API key
            zhipu_model: Zhipu model name
        """
        self.azure_model = azure_model
        self.azure_client = None
        azure_endpoint = azure_endpoint or os.getenv("AZURE_OPENAI_ENDPOINT")
        azure_api_key = azure_api_key or os.getenv("AZURE_OPENAI_API_KEY")

        if azure_endpoint and azure_api_key:
            self.azure_client = AzureOpenAI(
                azure_endpoint=azure_endpoint.rstrip("/"),
                api_key=azure_api_key,
                api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-02-15-preview")
            )
        else:
            print("Warning: Azure OpenAI client not initialized. Set AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY.")

        # Zhipu AI for vision reasoning
        zhipu_api_key = zhipu_api_key or os.getenv("ZHIPU_API_KEY")
        if ZhipuAI:
            self.zhipu_client = ZhipuAI(api_key=zhipu_api_key) if zhipu_api_key else None
            self.zhipu_model = zhipu_model
        else:
            self.zhipu_client = None
            print("Warning: Zhipu client not initialized")

    def generate_text(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 2000
    ) -> str:
        """
        Generate text using Azure OpenAI (gpt-5.2)

        Args:
            prompt: User prompt
            system_prompt: System instruction
            temperature: Sampling temperature (lower = more deterministic)
            max_tokens: Maximum response length

        Returns:
            Generated text response
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        if not self.azure_client:
            return "[LLM Error: Azure OpenAI client not initialized]"

        try:
            response = self.azure_client.chat.completions.create(
                model=self.azure_model,
                messages=messages,
                temperature=temperature,
                max_completion_tokens=max_tokens  # Fixed: use max_completion_tokens for newer models
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"Azure OpenAI API error: {e}")
            return f"[LLM Error: {str(e)}]"

    def analyze_image(
        self,
        image_path: str,
        prompt: str,
        temperature: float = 0.3
    ) -> str:
        """
        Analyze image using Zhipu GLM-4.1V-Thinking-Flash

        Args:
            image_path: Path to image file (SVG will be converted to PNG)
            prompt: Analysis instruction
            temperature: Sampling temperature

        Returns:
            Analysis result text
        """
        if not self.zhipu_client:
            return "[Error: Zhipu client not initialized]"

        # Convert SVG to PNG if needed
        try:
            from pathlib import Path
            image_path_obj = Path(image_path)

            if image_path_obj.suffix.lower() == '.svg':
                # Convert SVG to PNG using matplotlib/cairosvg
                try:
                    import cairosvg
                    png_path = str(image_path_obj.with_suffix('.png'))
                    cairosvg.svg2png(url=image_path, write_to=png_path, dpi=150)
                    image_path = png_path
                except ImportError:
                    # Fallback: use matplotlib to render SVG
                    import matplotlib.pyplot as plt
                    import matplotlib.image as mpimg
                    from PIL import Image

                    # Read SVG and save as PNG
                    png_path = str(image_path_obj.with_suffix('.png'))

                    # Use svglib if available
                    try:
                        from svglib.svglib import svg2rlg
                        from reportlab.graphics import renderPM
                        drawing = svg2rlg(image_path)
                        renderPM.drawToFile(drawing, png_path, fmt="PNG", dpi=150)
                    except ImportError:
                        # Last resort: just try to read as-is and hope it works
                        print(f"Warning: Cannot convert SVG to PNG. Trying to send SVG directly...")
                        pass

                    image_path = png_path if Path(png_path).exists() else image_path
        except Exception as e:
            print(f"Warning: SVG conversion failed: {e}. Trying original file...")

        # Read and encode image
        try:
            with open(image_path, 'rb') as f:
                image_data = base64.b64encode(f.read()).decode('utf-8')

            # Detect image format
            if image_path.lower().endswith('.png'):
                mime_type = "image/png"
            elif image_path.lower().endswith('.jpg') or image_path.lower().endswith('.jpeg'):
                mime_type = "image/jpeg"
            else:
                mime_type = "image/png"  # Default to PNG

            image_url = f"data:{mime_type};base64,{image_data}"
        except Exception as e:
            return f"[Image Read Error: {str(e)}]"

        try:
            response = self.zhipu_client.chat.completions.create(
                model=self.zhipu_model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": image_url}}
                        ]
                    }
                ]
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"Zhipu API error: {e}")
            return f"[Vision LLM Error: {str(e)}]"

    def generate_figure_interpretation(
        self,
        figure_path: str,
        figure_type: str,
        context: Dict
    ) -> Dict[str, str]:
        """
        Generate academic-quality figure interpretation

        Args:
            figure_path: Path to figure file
            figure_type: "shap" or "attention"
            context: Additional context (evidence, knowledge base, etc.)

        Returns:
            Dict with 'caption', 'analysis', 'safety_implications'
        """
        if figure_type == "shap":
            prompt = f"""You are a nuclear safety expert analyzing SHAP feature importance visualization.

Context:
- Scenario: SBLOCA (Small Break Loss of Coolant Accident)
- Top features identified: {context.get('top_features', [])}
- Model uncertainty: {context.get('uncertainty', 'N/A')}

Please provide:
1. A publication-ready figure caption (1-2 sentences)
2. Detailed technical analysis (3-4 sentences) explaining:
   - Which variables dominate the model's decision
   - Physical interpretation in SBLOCA context
   - Consistency with nuclear safety principles
3. Safety implications (2-3 sentences)

Use formal academic language suitable for Nature/Science journals."""

        elif figure_type == "attention":
            prompt = f"""You are a nuclear safety expert analyzing Transformer attention heatmap.

Context:
- Scenario: SBLOCA transient analysis
- Time window: {context.get('time_window', 'N/A')}
- Critical timesteps identified: {context.get('critical_timesteps', [])}

Please provide:
1. A publication-ready figure caption (1-2 sentences)
2. Detailed technical analysis (3-4 sentences) explaining:
   - Which time periods receive highest attention
   - Whether attention aligns with SBLOCA transient physics
   - Temporal reasoning quality of the model
3. Safety implications (2-3 sentences)

Use formal academic language suitable for Nature/Science journals."""

        else:
            return {"error": f"Unknown figure type: {figure_type}"}

        # Use vision model to analyze the figure
        analysis_text = self.analyze_image(figure_path, prompt)

        # Parse response into structured format
        # (Simple parsing - can be enhanced with structured output)
        lines = analysis_text.split('\n')
        result = {
            "caption": "",
            "analysis": "",
            "safety_implications": "",
            "raw_response": analysis_text
        }

        # Basic parsing logic
        current_section = None
        for line in lines:
            line = line.strip()
            if "caption" in line.lower() or "figure" in line.lower():
                current_section = "caption"
            elif "analysis" in line.lower() or "technical" in line.lower():
                current_section = "analysis"
            elif "safety" in line.lower() or "implication" in line.lower():
                current_section = "safety_implications"
            elif line and current_section:
                result[current_section] += line + " "

        # Fallback: if parsing fails, put everything in analysis
        if not result["analysis"]:
            result["analysis"] = analysis_text

        return result

    def generate_arbitration_reasoning(
        self,
        arbitration_result: Dict,
        evidence: Dict,
        knowledge_base: Dict
    ) -> str:
        """
        Generate natural language explanation for arbitration decision

        Args:
            arbitration_result: Output from Arbitrator
            evidence: Raw evidence from Interpreter
            knowledge_base: Domain knowledge

        Returns:
            Detailed reasoning text
        """
        system_prompt = """You are a nuclear safety AI system explaining model arbitration decisions.
Your explanations must be:
- Technically precise
- Grounded in nuclear physics
- Suitable for safety-critical documentation
- Clear about uncertainty and limitations"""

        prompt = f"""Explain the following arbitration decision:

Decision: {arbitration_result.get('decision', 'N/A')}
Mode: {arbitration_result.get('mode', 'N/A')}
Spatial Consistency Score: {arbitration_result.get('S_spatial', 'N/A')}
Temporal Consistency Score: {arbitration_result.get('S_temporal', 'N/A')}
Overall Score: {arbitration_result.get('S_t', 'N/A')}

Evidence:
- Model identified features: {evidence.get('shap_top_features', [])}
- Expected critical features: {knowledge_base.get('critical_variables', {}).get('primary', [])}
- Model attention focused on timesteps: {evidence.get('attention_peaks', [])}
- Expected transient window: {knowledge_base.get('physical_rules', [{}])[1].get('description', 'N/A')}

Provide a 3-4 sentence explanation of:
1. Why this decision was made
2. What evidence supports or contradicts it
3. What this means for model trustworthiness in SBLOCA scenarios"""

        return self.generate_text(prompt, system_prompt, temperature=0.2)


# Convenience function for global access
_global_llm_client = None

def get_llm_client() -> LLMOrchestrator:
    """Get or create global LLM client instance"""
    global _global_llm_client
    if _global_llm_client is None:
        _global_llm_client = LLMOrchestrator()
    return _global_llm_client
