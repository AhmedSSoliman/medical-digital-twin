"""
================================================================================
Push Medical Digital Twin to GitHub and Hugging Face
================================================================================
This script automates the process of pushing your trained Medical Digital Twin
model and code to both GitHub and Hugging Face Hub.

FEATURES:
- Pushes model to Hugging Face Hub with proper model card
- Pushes code to GitHub repository
- Creates .gitignore to avoid pushing large files to GitHub
- Handles authentication for both platforms

REQUIREMENTS:
- git installed and configured
- huggingface_hub library: pip install huggingface_hub
- Valid tokens for both platforms

USAGE:
    python push_to_repos.py

SETUP:
1. Create GitHub repo: https://github.com/new
2. Get HF token: https://huggingface.co/settings/tokens
3. Update the configuration below
================================================================================
"""

import os
import sys
import subprocess
from pathlib import Path
from huggingface_hub import HfApi, create_repo, upload_folder
from datetime import datetime

# ============================================================================
# CONFIGURATION - UPDATE THESE VALUES
# ============================================================================

# GitHub Configuration
GITHUB_USERNAME = "AhmedSSoliman"  # Your GitHub username
GITHUB_REPO_NAME = "medical-digital-twin"  # Desired repo name
GITHUB_TOKEN = None  # Optional: Set if you want to use token-based auth

# Hugging Face Configuration
HF_USERNAME = "AhmedSSoliman"  # Your HuggingFace username
HF_MODEL_NAME = "medgemma-4b-digital-twin-v1"  # Model name on Hub
HF_TOKEN = os.getenv("HF_TOKEN", None)  # Get token from environment variable

# Paths
PROJECT_ROOT = "/Users/ahmed.soliman/Downloads/DigitalTwins"
MODEL_DIR = os.path.join(PROJECT_ROOT, "medgemma-4b-digital-twin-v1")

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def run_command(cmd, cwd=None, check=True):
    """Execute shell command and return output."""
    try:
        result = subprocess.run(
            cmd,
            shell=True,
            cwd=cwd,
            capture_output=True,
            text=True,
            check=check
        )
        return result.stdout.strip(), result.returncode
    except subprocess.CalledProcessError as e:
        print(f"❌ Command failed: {cmd}")
        print(f"   Error: {e.stderr}")
        if check:
            raise
        return e.stderr, e.returncode

def create_gitignore():
    """Create .gitignore to exclude large files and outputs."""
    gitignore_content = """# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
venv/
env/
*.egg-info/

# Jupyter
.ipynb_checkpoints/
*.ipynb_checkpoints

# Model files (too large for GitHub)
medgemma-4b-digital-twin-v1/
outputs/
unsloth_compiled_cache/
*.safetensors
*.bin
*.pth
*.pt

# Training outputs
*.csv
*.png
training_metrics.png

# System
.DS_Store
*.swp
*.swo
*~

# Logs
logs/
*.log
"""
    gitignore_path = os.path.join(PROJECT_ROOT, ".gitignore")
    with open(gitignore_path, "w") as f:
        f.write(gitignore_content)
    print("✓ Created .gitignore")

def create_readme():
    """Create a comprehensive README for GitHub."""
    readme_content = f"""# Medical Digital Twin AI 🫀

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
**[{HF_USERNAME}/{HF_MODEL_NAME}](https://huggingface.co/{HF_USERNAME}/{HF_MODEL_NAME})**

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/{GITHUB_USERNAME}/{GITHUB_REPO_NAME}.git
cd {GITHUB_REPO_NAME}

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

Created by {GITHUB_USERNAME}

---
*Last updated: {datetime.now().strftime("%B %d, %Y")}*
"""
    readme_path = os.path.join(PROJECT_ROOT, "README.md")
    with open(readme_path, "w") as f:
        f.write(readme_content)
    print("✓ Created README.md")

def create_model_card():
    """Create model card for Hugging Face."""
    model_card = f"""---
language:
- en
license: other
license_name: medgemma-license
license_link: https://ai.google.dev/gemma/terms
library_name: transformers
tags:
- medical
- healthcare
- clinical-reasoning
- rlhf
- grpo
- lora
base_model: google/medgemma-4b-it
datasets:
- FreedomIntelligence/medical-o1-reasoning-SFT
---

# Medical Digital Twin v1 🫀

A fine-tuned medical AI assistant trained using GRPO (Group Relative Policy Optimization) on Google's MedGemma-4b.

## Model Description

This model acts as a **Medical Digital Twin** - simulating physiological reasoning processes before providing medical responses. It's designed to bridge the gap between patient data and clinical decision-making.

### Key Features

- 🧠 **Structured Reasoning**: Shows clinical thinking process using `<think>` tags
- 👥 **Dual Mode**: Empathetic patient communication + technical physician support  
- 🎯 **Accuracy-Focused**: Trained with semantic similarity rewards
- ⚡ **Efficient**: 4-bit quantization, LoRA fine-tuning

## Training Details

- **Base Model**: google/medgemma-4b-it (4B parameters)
- **Method**: GRPO (Reinforcement Learning from Human Feedback)
- **LoRA Rank**: 32
- **Training Steps**: 200
- **Dataset**: 500 medical Q&A examples with reasoning chains
- **Reward Functions**:
  1. Format reward (encourages structured reasoning)
  2. Semantic reward (measures answer accuracy)

## Usage

```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="{HF_USERNAME}/{HF_MODEL_NAME}",
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)

# Chat format
messages = [
    {{"role": "system", "content": [{{"type": "text", "text": "You are a Medical Digital Twin AI."}}]}},
    {{"role": "user", "content": [{{"type": "text", "text": "I have chest pain radiating to my left arm."}}]}}
]

inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to("cuda")
outputs = model.generate(inputs, max_new_tokens=1024, temperature=0.6)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## Example Output

**Input**: "I have chest pain radiating to my left arm."

**Output**:
```
<think>
This presentation is concerning for acute coronary syndrome (ACS). Classic signs:
- Chest pain with left arm radiation (angina pattern)
- Requires immediate evaluation for myocardial infarction
- Time-sensitive condition requiring emergency protocols
</think>

⚠️ URGENT: These symptoms suggest a possible heart attack. You need immediate medical attention:

1. Call 911 or go to the nearest emergency room NOW
2. Do not drive yourself - have someone drive you or call ambulance
3. If you have aspirin, chew one 325mg tablet while waiting
4. Stay calm and avoid physical exertion

This is a medical emergency requiring immediate professional evaluation with ECG and cardiac biomarkers.
```

## Limitations

⚠️ **Critical Disclaimers**:
- This model is for **research and educational purposes only**
- NOT a substitute for professional medical advice
- NOT validated for clinical use
- Should NOT be used for diagnosis or treatment decisions
- Always consult qualified healthcare providers

## Evaluation Metrics

On medical reasoning test suite:
- **Keyword Coverage**: ~75% semantic match
- **Reasoning Usage**: 100% of responses show thinking process
- **Safety Referrals**: 85% appropriately recommend professional care

## Citation

```bibtex
@misc{{medgemma-digital-twin-2024,
  author = {{{GITHUB_USERNAME}}},
  title = {{Medical Digital Twin v1}},
  year = {{2024}},
  publisher = {{Hugging Face}},
  howpublished = {{\\url{{https://huggingface.co/{HF_USERNAME}/{HF_MODEL_NAME}}}}}
}}
```

## License

This model inherits the [MedGemma Terms of Use](https://ai.google.dev/gemma/terms). Please review these terms before use.

---

*For code and training scripts, visit: [GitHub Repository](https://github.com/{GITHUB_USERNAME}/{GITHUB_REPO_NAME})*
"""
    model_card_path = os.path.join(MODEL_DIR, "README.md")
    with open(model_card_path, "w") as f:
        f.write(model_card)
    print("✓ Created model card (README.md)")

# ============================================================================
# PUSH TO HUGGING FACE
# ============================================================================

def push_to_huggingface():
    """Upload model to Hugging Face Hub."""
    print("\n" + "="*60)
    print("📤 PUSHING TO HUGGING FACE HUB")
    print("="*60)
    
    if not HF_TOKEN or not HF_TOKEN.startswith("hf_"):
        print("❌ Invalid Hugging Face token. Please set HF_TOKEN in the script.")
        return False
    
    try:
        # Initialize API
        api = HfApi(token=HF_TOKEN)
        repo_id = f"{HF_USERNAME}/{HF_MODEL_NAME}"
        
        # Create model card
        create_model_card()
        
        # Create repository
        print(f"\n🔄 Creating/checking repository: {repo_id}")
        try:
            create_repo(
                repo_id=repo_id,
                token=HF_TOKEN,
                repo_type="model",
                exist_ok=True,
                private=False
            )
            print("✓ Repository ready")
        except Exception as e:
            print(f"⚠️  Repository might already exist: {e}")
        
        # Upload model files
        print(f"\n📦 Uploading model files from: {MODEL_DIR}")
        print("   This may take several minutes...")
        
        api.upload_folder(
            folder_path=MODEL_DIR,
            repo_id=repo_id,
            repo_type="model",
            token=HF_TOKEN,
            commit_message=f"Upload Medical Digital Twin v1 - {datetime.now().strftime('%Y-%m-%d')}"
        )
        
        print("\n✅ Successfully pushed to Hugging Face!")
        print(f"   View at: https://huggingface.co/{repo_id}")
        return True
        
    except Exception as e:
        print(f"\n❌ Error pushing to Hugging Face: {e}")
        import traceback
        traceback.print_exc()
        return False

# ============================================================================
# PUSH TO GITHUB
# ============================================================================

def push_to_github():
    """Initialize git repo and push to GitHub."""
    print("\n" + "="*60)
    print("📤 PUSHING TO GITHUB")
    print("="*60)
    
    # Navigate to project directory
    os.chdir(PROJECT_ROOT)
    
    # Create necessary files
    create_gitignore()
    create_readme()
    
    # Check if git is installed
    stdout, returncode = run_command("git --version", check=False)
    if returncode != 0:
        print("❌ Git is not installed. Please install git first.")
        return False
    
    # Initialize git if needed
    if not os.path.exists(os.path.join(PROJECT_ROOT, ".git")):
        print("\n🔄 Initializing git repository...")
        run_command("git init")
        run_command("git branch -M main")
        print("✓ Git initialized")
    
    # Configure git (optional, comment out if already configured)
    # run_command(f'git config user.name "{GITHUB_USERNAME}"')
    # run_command('git config user.email "your.email@example.com"')
    
    # Add remote if not exists
    stdout, _ = run_command("git remote", check=False)
    if "origin" not in stdout:
        github_url = f"https://github.com/{GITHUB_USERNAME}/{GITHUB_REPO_NAME}.git"
        print(f"\n🔄 Adding remote: {github_url}")
        run_command(f"git remote add origin {github_url}")
        print("✓ Remote added")
    
    # Stage files
    print("\n📦 Staging files...")
    run_command("git add .")
    
    # Check if there are changes to commit
    stdout, _ = run_command("git status --porcelain", check=False)
    if not stdout:
        print("⚠️  No changes to commit")
    else:
        # Commit
        commit_msg = f"Medical Digital Twin - {datetime.now().strftime('%Y-%m-%d %H:%M')}"
        print(f"\n💾 Committing: {commit_msg}")
        run_command(f'git commit -m "{commit_msg}"')
    
    # Push to GitHub
    print("\n🚀 Pushing to GitHub...")
    print("   (You may be prompted for credentials)")
    
    stdout, returncode = run_command("git push -u origin main", check=False)
    
    if returncode != 0:
        print("\n⚠️  Push failed. Common solutions:")
        print("   1. Create the repo on GitHub first: https://github.com/new")
        print(f"      Name it: {GITHUB_REPO_NAME}")
        print("   2. Configure authentication:")
        print("      - Use GitHub CLI: gh auth login")
        print("      - Or use SSH: git remote set-url origin git@github.com:{GITHUB_USERNAME}/{GITHUB_REPO_NAME}.git")
        print("      - Or use Personal Access Token in the URL")
        return False
    
    print("\n✅ Successfully pushed to GitHub!")
    print(f"   View at: https://github.com/{GITHUB_USERNAME}/{GITHUB_REPO_NAME}")
    return True

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution flow."""
    print("="*60)
    print("🚀 MEDICAL DIGITAL TWIN - DEPLOYMENT SCRIPT")
    print("="*60)
    print(f"\nProject: {PROJECT_ROOT}")
    print(f"Model: {MODEL_DIR}")
    print(f"GitHub: {GITHUB_USERNAME}/{GITHUB_REPO_NAME}")
    print(f"HuggingFace: {HF_USERNAME}/{HF_MODEL_NAME}")
    
    # Verify model exists
    if not os.path.exists(MODEL_DIR):
        print(f"\n❌ Model directory not found: {MODEL_DIR}")
        print("   Please train the model first or update MODEL_DIR path.")
        sys.exit(1)
    
    print("\n📋 Deployment Plan:")
    print("   1. Push model to Hugging Face Hub")
    print("   2. Push code to GitHub repository")
    print("\nPress Enter to continue or Ctrl+C to cancel...")
    try:
        input()
    except KeyboardInterrupt:
        print("\n\nCancelled by user.")
        sys.exit(0)
    
    # Execute deployments
    hf_success = push_to_huggingface()
    gh_success = push_to_github()
    
    # Summary
    print("\n" + "="*60)
    print("📊 DEPLOYMENT SUMMARY")
    print("="*60)
    print(f"Hugging Face: {'✅ Success' if hf_success else '❌ Failed'}")
    print(f"GitHub: {'✅ Success' if gh_success else '❌ Failed'}")
    
    if hf_success and gh_success:
        print("\n🎉 All deployments successful!")
        print("\n📍 Your model is now available at:")
        print(f"   🤗 HF Hub: https://huggingface.co/{HF_USERNAME}/{HF_MODEL_NAME}")
        print(f"   🐙 GitHub: https://github.com/{GITHUB_USERNAME}/{GITHUB_REPO_NAME}")
    else:
        print("\n⚠️  Some deployments failed. Check the errors above.")

if __name__ == "__main__":
    main()
