import os
from huggingface_hub import snapshot_download

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

snapshot_download(
    repo_id="NHirose/omnivla-original",
    local_dir="./omnivla-model",
    resume_download=True,
    max_workers=1,  # Single worker to avoid timeout issues
)
print("Download completed!")