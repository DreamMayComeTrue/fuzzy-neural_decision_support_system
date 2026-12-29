"""Download the Kaggle loan dataset and copy the labelled file to data/raw/train.csv.

Usage (from this folder):  pip install kagglehub  then  python download_data.py
"""
import glob
import os
import shutil

import kagglehub

# Download latest version
path = kagglehub.dataset_download("altruistdelhite04/loan-prediction-problem-dataset")
print("Path to dataset files:", path)

dest = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw")
os.makedirs(dest, exist_ok=True)
for f in glob.glob(os.path.join(path, "**", "*.csv"), recursive=True):
    name = os.path.basename(f)
    target = "train.csv" if name.lower().startswith("train") else name
    shutil.copy(f, os.path.join(dest, target))
    print("copied", name, "->", os.path.join("data", "raw", target))
