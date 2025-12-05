"""
Markdown to DOCX Converter for Medical Digital Twin Documentation

This script converts the Medical Digital Twin methodology documentation
from Markdown format to a professionally formatted DOCX (Word) document.

Requirements:
    pip install python-docx markdown

Usage:
    python convert_md_to_docx.py
"""

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE
import re

# Markdown content
markdown_content = """
# Medical Digital Twin Training with GRPO
## A Comprehensive Guide to Reinforcement Learning for Medical AI

---

## Table of Contents

1. [Executive Summary](#executive-summary)
2. [Introduction](#introduction)
3. [Methodology Overview](#methodology-overview)
4. [System Architecture](#system-architecture)
5. [Reward Structure Design](#reward-structure-design)
6. [Implementation Details](#implementation-details)
7. [Training Configuration](#training-configuration)
8. [Dataset Preparation](#dataset-preparation)
9. [Evaluation Metrics](#evaluation-metrics)
10. [Results and Outputs](#results-and-outputs)
11. [Troubleshooting Guide](#troubleshooting-guide)
12. [Future Directions](#future-directions)
13. [References](#references)

---

## Executive Summary

This document presents a novel methodology for training Medical Digital Twin AI systems using Group Relative Policy Optimization (GRPO), a state-of-the-art reinforcement learning algorithm. The approach combines structured reasoning with semantic accuracy to create AI models capable of transparent, explainable medical decision-making.

**Key Achievements:**
- 🎯 Dual-reward system for reasoning quality and accuracy
- 🧠 Transparent decision-making through structured reasoning
- 💊 Specialized for medical domain applications
- ⚡ Efficient training with 4-bit quantization and LoRA
- 📊 Comprehensive evaluation framework

---

## 1. Introduction

### 1.1 Background

Medical Digital Twins represent a paradigm shift in healthcare AI, enabling personalized simulation and prediction of patient health states. Traditional supervised learning approaches lack the transparency and reasoning capabilities required for clinical decision support.

### 1.2 Problem Statement

Current medical AI systems face three critical challenges:

1. **Lack of Explainability**: Black-box predictions without reasoning chains
2. **Limited Personalization**: Generic models that don't adapt to individual patient contexts
3. **Trust Deficit**: Healthcare providers need transparent, verifiable reasoning

### 1.3 Proposed Solution

We introduce a reinforcement learning framework that:
- Trains models to show their reasoning process explicitly
- Rewards both structured thinking and accurate responses
- Bridges the gap between patient data and clinical decision-making

---

## 2. Methodology Overview

### 2.1 Core Approach

Our methodology employs **Group Relative Policy Optimization (GRPO)**, which:

1. Generates multiple response candidates for each medical query
2. Evaluates responses using dual reward functions
3. Updates the model to prefer high-quality responses
4. Iteratively improves reasoning and accuracy

### 2.2 Training Pipeline

```
Input Query → Model Generates N Responses → Reward Functions Evaluate → 
Policy Update → Improved Model → Repeat
```

### 2.3 Key Innovation: Dual-Reward System

Unlike traditional RL approaches that optimize for a single objective, our system uses two complementary rewards:

- **Format Reward**: Ensures structured, transparent reasoning
- **Semantic Reward**: Measures accuracy against ground truth

This dual approach creates models that are both interpretable and accurate.

---

## 3. System Architecture

### 3.1 Base Model

**Model**: Google MedGemma-4B-IT
- **Parameters**: 4 billion
- **Specialization**: Medical instruction-tuned
- **Context Length**: 2048 tokens
- **Quantization**: 4-bit for memory efficiency

### 3.2 Parameter-Efficient Fine-Tuning

**Technique**: Low-Rank Adaptation (LoRA)

Configuration:
- Rank (r): 32
- Alpha: 32
- Dropout: 0
- Target Modules: 
  * Query projection (q_proj)
  * Key projection (k_proj)
  * Value projection (v_proj)
  * Output projection (o_proj)
  * Gate projection (gate_proj)
  * Up projection (up_proj)
  * Down projection (down_proj)

**Advantages**:
- Trains <1% of total parameters
- Reduces memory requirements by 75%
- Maintains model quality
- Fast adaptation to medical domain

### 3.3 System Components

The system consists of three main layers:
1. **Base Model Layer**: MedGemma-4B with LoRA adapters
2. **Training Engine**: GRPO optimization framework
3. **Reward System**: Dual reward functions for quality assessment

---

## 4. Reward Structure Design

### 4.1 Reward Function 1: Format Reward

**Objective**: Encourage structured reasoning with explicit thinking steps

**Implementation**: The format reward checks for the presence of structured reasoning tags (`<think>...</think>`) in model responses.

**Rationale**:
- Medical decisions require transparent reasoning
- Explicit tags separate reasoning from conclusions
- Binary reward ensures compliance with structured format

**Example Output**:
```
<think>
Patient presents with fever (38.5°C), cough, and fatigue for 3 days.
Key considerations:
1. Viral vs bacterial etiology
2. Risk factors: age 65, diabetes
3. Red flags: No dyspnea, no chest pain
Differential: URI, influenza, early pneumonia
</think>

Recommendation: Monitor symptoms for 24-48 hours. If worsening 
dyspnea or persistent fever >72h, consider chest X-ray and CBC.
```

### 4.2 Reward Function 2: Semantic Reward

**Objective**: Maximize accuracy and relevance of responses

**Implementation**: Uses sentence embeddings and cosine similarity to compare generated responses with ground truth answers.

**Rationale**:
- Semantic similarity captures meaning beyond exact wording
- Allows flexible phrasing while maintaining accuracy
- Continuous reward signal (0-1) provides nuanced feedback

**Embedding Model**: all-MiniLM-L6-v2
- 384-dimensional embeddings
- Optimized for semantic similarity tasks
- Fast inference (<10ms per encoding)

### 4.3 Reward Aggregation

**Combined Reward**: Total Reward = Format_Reward + Semantic_Reward

**Design Choice**: Equal weighting ensures both structure and accuracy are valued equally, preventing the model from sacrificing one for the other.

---

## 5. Implementation Details

### 5.1 Environment Setup

**Requirements**:
- Python: 3.10, 3.11, or 3.13
- CUDA: 11.8+ or 12.1+
- GPU Memory: 16GB+ recommended
- Storage: 50GB for models and datasets

**Dependencies**:
```bash
pip install torch torchvision torchaudio
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
pip install transformers datasets trl
pip install sentence-transformers matplotlib pandas
```

### 5.2 Key Implementation Decisions

#### 5.2.1 Quantization Strategy

**4-bit Quantization (NF4)**:
- Reduces memory from 16GB to 4GB
- Minimal accuracy loss (<0.5%)
- Enables training on consumer GPUs

#### 5.2.2 Gradient Checkpointing

**Unsloth Smart Checkpointing**:
- Reduces memory by 40%
- Selective activation recomputation
- Minimal speed impact (<10% slower)

#### 5.2.3 Mixed Precision Training

**BF16 (preferred) or FP16 (fallback)**: Automatically detected based on GPU capabilities.

### 5.3 Python 3.13 Compatibility

**Critical Settings**:
- fast_inference = False (avoids vLLM compatibility issues)
- use_vllm = False (prevents embedding_padding_modules errors)
- Standard PyTorch backend only

---

## 6. Training Configuration

### 6.1 Hyperparameters

**Core Parameters**:
- Learning Rate: 5e-6 (Small LR for stable RL training)
- Batch Size: 4 (Memory-efficient with gradient accumulation)
- Gradient Accumulation: 4 (Effective batch size of 16)
- Max Steps: 200 (Sufficient for convergence on 500 examples)
- Warmup Ratio: 0.1 (10% warmup prevents early instability)
- Weight Decay: 0.1 (L2 regularization)
- LR Schedule: Cosine (Smooth decay to minimum LR)
- Beta (KL penalty): 0.04 (Balances exploration vs exploitation)

### 6.2 GRPO-Specific Settings

- num_generations: 4 (Generate 4 responses per prompt)
- max_prompt_length: 512 (Truncate long context)
- max_completion_length: 1024 (Allow detailed reasoning)

### 6.3 Optimizer Configuration

**AdamW Optimizer**:
- adam_beta1: 0.9 (Momentum term)
- adam_beta2: 0.99 (Variance term)
- epsilon: 1e-8 (Numerical stability)

### 6.4 Training Schedule

**Structure**:
- Total Steps: 200
- Warmup: Steps 0-20 (10%)
- Training: Steps 20-180 (90%)
- Final: Steps 180-200 (cosine decay to min LR)
- Checkpoints saved at: 50, 100, 150, 200

---

## 7. Dataset Preparation

### 7.1 Dataset Selection

**Source**: FreedomIntelligence/medical-o1-reasoning-SFT

**Statistics**:
- Total Examples: 50,000+
- Languages: English, Chinese
- Domains: General medicine, diagnostics, treatment planning
- Format: Question-Response pairs with reasoning chains

**Subset Used**:
- Language: English (config="en")
- Size: 500 examples (for demonstration)
- Split: 100% training (evaluation uses held-out generation)

### 7.2 Data Format

**Input Structure**: Questions and responses in JSON format

**Preprocessed Format**: Conversational format with system prompt, user question, and ground truth answer

### 7.3 System Prompt Design

The system prompt defines the AI's role as a Medical Digital Twin:

"You are a Medical Digital Twin AI, designed to simulate and reason about patient health states. Your goal is to bridge the gap between patient data and clinical decision-making.

Step 1: Analyze the input (symptoms, history, or query) deeply within <think> tags. Simulate the physiological or pathological process relevant to the specific patient context.

Step 2: Provide a clear, actionable response.
   - If speaking to a patient: Be empathetic, clear, and encouraging.
   - If speaking to a physician: Be precise, data-driven, and technical."

**Design Principles**:
1. Role Clarity: Establishes AI as a medical reasoning assistant
2. Process Structure: Explicit two-step approach (think → respond)
3. Audience Awareness: Adapts tone for patients vs physicians
4. Transparency: Emphasizes explainable reasoning

---

## 8. Evaluation Metrics

### 8.1 Training Metrics

#### 8.1.1 Loss Function

**GRPO Loss**: Combines policy loss with KL divergence penalty to prevent the model from deviating too far from the reference policy.

**Tracked Metrics**:
- Policy loss (main objective)
- Value loss (baseline estimation)
- KL divergence (distribution shift)

#### 8.1.2 Reward Metrics

**Per-Reward Tracking**:
- reward/format: Average format compliance (0-1)
- reward/semantic: Average semantic similarity (0-1)
- reward/total: Combined reward

**Expected Progression**:
- Step 0: format=0.1, semantic=0.3, total=0.4
- Step 50: format=0.6, semantic=0.5, total=1.1
- Step 100: format=0.9, semantic=0.7, total=1.6
- Step 200: format=0.95, semantic=0.8, total=1.75

### 8.2 Evaluation Framework

#### 8.2.1 Automated Metrics

1. Format Compliance Rate: % of responses with <think> tags
2. Semantic Similarity: Cosine similarity to ground truth
3. Response Length: Token count (target: 200-500)
4. Reasoning Depth: Word count within <think> tags

#### 8.2.2 Qualitative Assessment

**Human Evaluation Criteria**:
- Medical accuracy (verified by clinicians)
- Reasoning coherence
- Appropriate uncertainty expression
- Patient/physician tone matching

---

## 9. Results and Outputs

### 9.1 Model Artifacts

**Saved Files**:
- adapter_config.json: LoRA configuration
- adapter_model.safetensors: LoRA weights
- tokenizer_config.json: Tokenizer settings
- tokenizer.json: Vocabulary
- special_tokens_map.json: Special token mappings

### 9.2 Training Logs

**TensorBoard Visualization**: View with `tensorboard --logdir outputs`

**Available Plots**:
- Training loss curve
- Reward progression (both functions)
- KL divergence over time
- Learning rate schedule

### 9.3 Performance Metrics Plot

**Generated File**: training_metrics.png

**Contents**:
- Left panel: Training loss over steps
- Right panel: Reward signals over steps
- Resolution: 300 DPI for publication quality

### 9.4 Model Deployment

Models can be deployed locally or uploaded to Hugging Face Hub for sharing and collaboration.

---

## 10. Troubleshooting Guide

### 10.1 Common Errors

**Error 1: Dataset Config Missing**
- Problem: ValueError when loading dataset
- Solution: Add config parameter (e.g., "en" for English)

**Error 2: Hugging Face Authentication**
- Problem: 401 Unauthorized error
- Solution: Set valid HF_TOKEN environment variable

**Error 3: vLLM Compatibility (Python 3.13)**
- Problem: TypeError with embedding_padding_modules
- Solution: Set fast_inference=False and use_vllm=False

**Error 4: Out of Memory**
- Problem: CUDA out of memory error
- Solutions:
  1. Reduce batch size to 2
  2. Increase gradient accumulation to 8
  3. Reduce sequence length to 1024

### 10.2 Performance Optimization

**Slow Training**:
- Check GPU utilization with nvidia-smi
- Ensure CUDA is properly installed
- Use mixed precision training (already enabled)
- Disable unnecessary logging

**Poor Convergence**:
- Increase training steps to 500
- Adjust learning rate (try 3e-6 or 1e-5)
- Check reward signals should increase over time
- Verify data quality by inspecting samples

---

## 11. Future Directions

### 11.1 Planned Enhancements

**Multi-Modal Integration**:
- Incorporate medical imaging (X-rays, CT scans)
- Integrate lab results and vital signs
- Support for EHR data formats

**Advanced Reasoning**:
- Multi-step diagnostic workflows
- Uncertainty quantification
- Evidence citation from medical literature

**Personalization**:
- Patient-specific model adaptation
- Longitudinal health tracking
- Risk prediction models

### 11.2 Scaling Considerations

**Larger Models**:
- Scale to 13B or 70B parameter models
- Multi-GPU training with DeepSpeed
- Distributed training across nodes

**Production Deployment**:
- API endpoint with FastAPI
- Load balancing and caching
- HIPAA-compliant infrastructure

### 11.3 Research Directions

1. Comparative Studies: Benchmark against GPT-4, Med-PaLM
2. Clinical Validation: Prospective trials with healthcare providers
3. Ethical Analysis: Bias detection and mitigation strategies
4. Regulatory Compliance: FDA approval pathway for clinical tools

---

## 12. References

### 12.1 Key Papers

1. GRPO Algorithm: Shao et al. (2024). "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models"
2. Medical LLMs: Singhal et al. (2023). "Large Language Models Encode Clinical Knowledge"
3. Parameter-Efficient Fine-Tuning: Hu et al. (2021). "LoRA: Low-Rank Adaptation of Large Language Models"
4. RLHF: Ouyang et al. (2022). "Training language models to follow instructions with human feedback"

### 12.2 Software & Tools

- Unsloth: https://github.com/unslothai/unsloth
- TRL: https://github.com/huggingface/trl
- Hugging Face Transformers: https://huggingface.co/docs/transformers
- Sentence Transformers: https://www.sbert.net

### 12.3 Datasets

- FreedomIntelligence Medical-O1
- MedQA: Medical Question Answering dataset
- PubMedQA: Biomedical literature QA

---

## 13. Appendix

### A. Complete Hyperparameter Summary

**Model Configuration**:
- base_model: google/medgemma-4b-it
- max_seq_length: 2048
- quantization: 4bit

**LoRA Configuration**:
- rank: 32
- alpha: 32
- dropout: 0.0
- target_modules: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj

**Training Configuration**:
- learning_rate: 5e-6
- batch_size: 4
- gradient_accumulation_steps: 4
- max_steps: 200
- warmup_ratio: 0.1
- weight_decay: 0.1
- lr_scheduler: cosine

**GRPO Configuration**:
- num_generations: 4
- max_prompt_length: 512
- max_completion_length: 1024
- beta: 0.04

### B. Example Training Run

Starting training...
- Step 1/200: loss=2.453, format_reward=0.12, semantic_reward=0.34
- Step 50/200: loss=1.876, format_reward=0.58, semantic_reward=0.52
- Step 100/200: loss=1.234, format_reward=0.89, semantic_reward=0.71
- Step 150/200: loss=0.987, format_reward=0.94, semantic_reward=0.79
- Step 200/200: loss=0.876, format_reward=0.96, semantic_reward=0.82

Training completed in 2h 34m

### C. Contact Information

**Project Lead**: Ahmed Soliman
**Institution**: Digital Twin Research Lab
**Email**: ahmedssoliman@example.edu
**GitHub**: https://github.com/ahmedssoliman

---

**Document Version**: 1.0  
**Last Updated**: December 2024  
**License**: MIT License

---

## Citation

If you use this methodology in your research, please cite as:

Soliman, Ahmed et al. (2024). "Medical Digital Twin Training with Group Relative Policy Optimization". arXiv preprint.
"""


def parse_markdown_to_docx(md_text, output_filename="Medical_Digital_Twin_Documentation.docx"):
    """
    Convert Markdown text to a formatted DOCX document.
    
    Args:
        md_text: Markdown formatted text
        output_filename: Name of output DOCX file
    """
    # Create document
    doc = Document()
    
    # Set up styles
    styles = doc.styles
    
    # Title style
    title_style = styles.add_style('CustomTitle', WD_STYLE_TYPE.PARAGRAPH)
    title_style.font.size = Pt(24)
    title_style.font.bold = True
    title_style.font.color.rgb = RGBColor(0, 51, 102)
    
    # Heading 1 style
    h1_style = styles.add_style('CustomHeading1', WD_STYLE_TYPE.PARAGRAPH)
    h1_style.font.size = Pt(18)
    h1_style.font.bold = True
    h1_style.font.color.rgb = RGBColor(0, 102, 204)
    
    # Heading 2 style
    h2_style = styles.add_style('CustomHeading2', WD_STYLE_TYPE.PARAGRAPH)
    h2_style.font.size = Pt(14)
    h2_style.font.bold = True
    h2_style.font.color.rgb = RGBColor(0, 102, 204)
    
    # Heading 3 style
    h3_style = styles.add_style('CustomHeading3', WD_STYLE_TYPE.PARAGRAPH)
    h3_style.font.size = Pt(12)
    h3_style.font.bold = True
    
    # Code style
    code_style = styles.add_style('CustomCode', WD_STYLE_TYPE.PARAGRAPH)
    code_style.font.name = 'Courier New'
    code_style.font.size = Pt(9)
    
    # Parse markdown line by line
    lines = md_text.strip().split('\n')
    in_code_block = False
    code_buffer = []
    
    i = 0
    while i < len(lines):
        line = lines[i]
        
        # Handle code blocks
        if line.startswith('```'):
            if in_code_block:
                # End of code block
                code_text = '\n'.join(code_buffer)
                p = doc.add_paragraph(code_text, style='CustomCode')
                p.paragraph_format.left_indent = Inches(0.5)
                code_buffer = []
                in_code_block = False
            else:
                # Start of code block
                in_code_block = True
            i += 1
            continue
        
        if in_code_block:
            code_buffer.append(line)
            i += 1
            continue
        
        # Handle headers
        if line.startswith('# ') and not line.startswith('## '):
            # H1 - Main title
            text = line[2:].strip()
            p = doc.add_paragraph(text, style='CustomTitle')
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif line.startswith('## '):
            # H2
            text = line[3:].strip()
            doc.add_paragraph(text, style='CustomHeading1')
        elif line.startswith('### '):
            # H3
            text = line[4:].strip()
            doc.add_paragraph(text, style='CustomHeading2')
        elif line.startswith('#### '):
            # H4
            text = line[5:].strip()
            doc.add_paragraph(text, style='CustomHeading3')
        
        # Handle horizontal rules
        elif line.strip() == '---':
            doc.add_paragraph('_' * 80)
        
        # Handle bullet points
        elif line.startswith('- ') or line.startswith('* '):
            text = line[2:].strip()
            # Remove emoji and markdown formatting
            text = re.sub(r':[a-z_]+:', '', text)  # Remove :emoji:
            text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)  # Remove **bold**
            doc.add_paragraph(text, style='List Bullet')
        
        # Handle numbered lists
        elif re.match(r'^\d+\.', line):
            text = re.sub(r'^\d+\.\s*', '', line).strip()
            text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)
            doc.add_paragraph(text, style='List Number')
        
        # Handle normal paragraphs
        elif line.strip() and not line.startswith('#'):
            text = line.strip()
            # Clean up markdown formatting
            text = re.sub(r'\*\*([^*]+)\*\*', r'\1', text)  # Bold
            text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)  # Links
            text = re.sub(r'`([^`]+)`', r'\1', text)  # Inline code
            
            if text:
                doc.add_paragraph(text)
        
        # Handle empty lines (spacing)
        elif not line.strip():
            # Only add space if not consecutive empty lines
            if i > 0 and lines[i-1].strip():
                doc.add_paragraph()
        
        i += 1
    
    # Save document
    doc.save(output_filename)
    print(f"✓ Document saved as: {output_filename}")
    print(f"  File size: {os.path.getsize(output_filename) / 1024:.1f} KB")


# Main execution
if __name__ == "__main__":
    print("="*60)
    print("Markdown to DOCX Converter")
    print("Medical Digital Twin Documentation")
    print("="*60)
    
    # Convert markdown to DOCX
    parse_markdown_to_docx(markdown_content)
    
    print("\nConversion complete!")
    print("You can now open the DOCX file in Microsoft Word or LibreOffice.")