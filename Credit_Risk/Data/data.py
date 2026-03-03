import kagglehub
import os
import shutil

# Download latest version
path = kagglehub.dataset_download("uciml/german-credit")

print("Path to dataset files:", path)

# Check if path exists
if not os.path.exists(path):
    print(f"Error: Path does not exist: {path}")
    # Try to find the actual path
    base_path = os.path.dirname(path)
    print(f"Checking base path: {base_path}")
    if os.path.exists(base_path):
        print("Contents of base path:", os.listdir(base_path))
else:
    print("Path exists, contents:", os.listdir(path))
    
# Move files to Data/ directory
for root, dirs, files in os.walk(path):
    for filename in files:
        if filename.endswith(".csv"):
            src = os.path.join(root, filename)
            dst = os.path.join("Data", filename)
            shutil.copy2(src, dst)
            print(f"Copied {filename} to Data/")
        