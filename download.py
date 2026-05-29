from huggingface_hub import hf_hub_download
# Physics, scientific reasoning: hf_hub_download(repo_id="camel-ai/physics", repo_type="dataset", filename="physics.zip",local_dir="datasets/", local_dir_use_symlinks=False)

from huggingface_hub import snapshot_download
from pathlib import Path

mistral_models_path = Path.home().joinpath('mistral_models', '7B-Instruct-v0.3')
mistral_models_path.mkdir(parents=True, exist_ok=True)

snapshot_download(repo_id="mistralai/Mistral-7B-Instruct-v0.3", allow_patterns=["params.json", "consolidated.safetensors", "tokenizer.model.v3"], local_dir=mistral_models_path)
