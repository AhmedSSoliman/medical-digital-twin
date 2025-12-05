# Medical Digital Twin AI 🫀

A fine-tuned Medical AI assistant built on Google's MedGemma-4b using GRPO (Group Relative Policy Optimization).

## 🌟 Features

- **Structured Reasoning**: Uses `<think>` tags to show clinical reasoning process
- **Dual Persona**: Empathetic patient support + technical physician assistance
- **RLHF Training**: Trained with reinforcement learning from human feedback
- **Semantic Rewards**: Learns accurate medical responses using embedding similarity
- **Production Ready**: Includes evaluation suite and interactive chat interface

## 🏗️ Architecture

- **Base Model**: [google/medgemma-4b-it](https://huggingface.co/google/medgemma-4b-it)
- **Training Method**: GRPO (Policy Optimization for LLMs)
- **Parameters**: 4B with LoRA (rank 32)
- **Quantization**: 4-bit for efficient inference
- **Dataset**: [FreedomIntelligence/medical-o1-reasoning-SFT](https://huggingface.co/datasets/FreedomIntelligence/medical-o1-reasoning-SFT)

## 📦 Model

The trained model is available on Hugging Face Hub:
**[AhmedSSoliman/medgemma-4b-digital-twin-v1](https://huggingface.co/AhmedSSoliman/medgemma-4b-digital-twin-v1)**

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/AhmedSSoliman/medical-digital-twin.git
cd medical-digital-twin

# Install dependencies
pip install torch transformers unsloth sentence-transformers streamlit
```

### Interactive Chat

```bash
python chat_medical_twin.py
```

### Web Interface (Streamlit)

```bash
streamlit run webapp.py
```

### Run Evaluation

```bash
python test_medical_twin.py
```

## 📊 Training Details

- **Training Steps**: 200
- **Batch Size**: 4 (effective 16 with gradient accumulation)
- **Learning Rate**: 5e-6 with cosine schedule
- **Reward Functions**:
  1. Format Reward: Encourages `<think>` tag usage
  2. Semantic Reward: Measures answer accuracy via cosine similarity

## 📝 Files

- `DigitalTwins.ipynb` - Complete training notebook
- `chat_medical_twin.py` - Interactive CLI chat interface
- `test_medical_twin.py` - Comprehensive evaluation suite
- `webapp.py` - Streamlit web interface
- `push_to_repos.py` - Deployment script

## ⚠️ Disclaimer

This model is for **research and educational purposes only**. It should not be used as a substitute for professional medical advice, diagnosis, or treatment. Always consult qualified healthcare providers for medical decisions.

## 📄 License

This project uses the MedGemma model which has specific usage terms. Please review:
- [MedGemma Terms of Use](https://ai.google.dev/gemma/terms)

## 🙏 Acknowledgments

- Google for MedGemma base model
- Unsloth AI for training optimizations
- FreedomIntelligence for the medical reasoning dataset

## 📧 Contact

Created by AhmedSSoliman

---
*Last updated: December 05, 2025*
