import os
from ucimlrepo import fetch_ucirepo
import pandas as pd

def download_data():
    print("Fetching German Credit Dataset from UCI...")
    # 144 is the ID for the German Credit Dataset
    dataset = fetch_ucirepo(id=144)
    
    X = dataset.data.features
    y = dataset.data.targets
    
    os.makedirs("data/raw", exist_ok=True)
    
    # Save to CSV for easy access
    X.to_csv("data/raw/features.csv", index=False)
    y.to_csv("data/raw/targets.csv", index=False)
    
    print(f"Features shape: {X.shape}")
    print(f"Targets shape: {y.shape}")
    print("Dataset saved to data/raw/features.csv and data/raw/targets.csv")

if __name__ == "__main__":
    download_data()
