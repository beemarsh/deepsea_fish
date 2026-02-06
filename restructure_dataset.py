import os
import shutil
import pandas as pd
from tqdm import tqdm

SOURCE_DIR = "./dataset/Classification"
DEST_DIR = "dataset_YOLO_classification"

LABEL_MAP = {
    'empty': 'empty',
    'valid': 'fish'
}

def process_split(csv_file, split_name):
    print(f"Processing {split_name}...")
    
    df = pd.read_csv(csv_file)
    
    # Create split folders (e.g., deep_sea_yolo_cls/train/empty)
    for label in ['empty', 'fish']:
        os.makedirs(os.path.join(DEST_DIR, split_name, label), exist_ok=True)
    
    # Loop through every row
    for index, row in tqdm(df.iterrows(), total=df.shape[0]):
        # 1. Construct Source Path
        # CSV ID looks like: 7117/empty/7117_no_fish_2_f000000
        relative_path = row['ID'] + ".jpg" 
        src_path = os.path.join(SOURCE_DIR, relative_path)
        
        # 2. Determine Class (Fish or Empty)
        raw_class = row['classes'] # e.g., 'empty' or 'valid'
        if raw_class not in LABEL_MAP:
            continue # Skip unknown classes
            
        target_class = LABEL_MAP[raw_class]
        
        # 3. Construct Destination Path
        # e.g., deep_sea_yolo_cls/train/empty/7117_no_fish_...jpg
        file_name = os.path.basename(src_path)
        dest_path = os.path.join(DEST_DIR, split_name, target_class, file_name)
        
        # 4. Copy the file (Use copy2 to preserve metadata)
        if os.path.exists(src_path):
            shutil.copy2(src_path, dest_path)
        else:
            # Sometimes CSVs have missing files, just log it
            print(f"Missing: {src_path}")
            pass

if __name__ == "__main__":
    process_split(f'{SOURCE_DIR}/train.csv', 'train')
    process_split(f'{SOURCE_DIR}/val.csv', 'val')
    process_split(f'{SOURCE_DIR}/test.csv', 'test')
    
    print("\nDataset setup complete! Your data is in 'deep_sea_yolo_cls'")