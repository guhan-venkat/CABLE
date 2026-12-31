from huggingface_hub import snapshot_download
print(snapshot_download(repo_id="NeurdyLab/NeuroBOLT", repo_type="dataset", local_dir="/data/hf", allow_patterns=["EEG_set/*","fMRI_difumo64/*"]))
