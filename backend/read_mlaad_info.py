
from huggingface_hub import hf_hub_download

dataset_name = "mueller91/MLAAD-tiny"

readme_path = hf_hub_download(
    repo_id=dataset_name,
    filename="README.md",
    repo_type="dataset"
)

print("README LOCATION:", readme_path)

with open(readme_path, "r", encoding="utf-8") as file:
    print(file.read())
