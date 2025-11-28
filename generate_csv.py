import os
import random
import logging
import numpy as np
import pandas as pd
from PIL import Image
from deepface import DeepFace

# -------------------------------
# Setup logging
# -------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("image_processing_debug.log"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger("ImageProcessor")


random.seed(42)


DATA_FOLDER = r"D:\college\Ai\AS2\proper\masked_dataset"
OUTPUT_FILE = "masked_dataset_processed.csv"


IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif')

processed_images = []


splits = [d for d in os.listdir(DATA_FOLDER) if os.path.isdir(os.path.join(DATA_FOLDER, d))]
log.info(f"Dataset splits detected: {splits}")

for split_name in splits:
    split_path = os.path.join(DATA_FOLDER, split_name)
    log.info(f"Processing split: {split_name}")

    # Loop over emotion categories
    for emotion_label in os.listdir(split_path):
        emotion_path = os.path.join(split_path, emotion_label)
        if not os.path.isdir(emotion_path):
            log.warning(f"Skipping non-folder: {emotion_path}")
            continue

        log.info(f"Processing emotion folder: {emotion_label}")

        for img_file in os.listdir(emotion_path):
            if not img_file.lower().endswith(IMAGE_EXTENSIONS):
                continue

            img_path = os.path.join(emotion_path, img_file)
            log.debug(f"Opening image: {img_path}")

            try:
       
                with Image.open(img_path) as img:
                    img_gray = img.convert('L')
                    img_resized = img_gray.resize((48, 48))
                    pixels_flat = np.array(img_resized, dtype=np.uint8).flatten().tolist()

             
                try:
                    img_rgb = Image.open(img_path).convert('RGB')
                    result = DeepFace.analyze(
                        np.array(img_rgb),
                        actions=['age', 'gender'],
                        enforce_detection=False,
                        silent=True
                    )
                    if isinstance(result, list):
                        result = result[0]

                    age_pred = result.get('age', random.randint(18, 80))
                    gender_pred = result.get('dominant_gender', random.choice(['Male', 'Female']))
                    log.info(f"{img_file} -> Age: {age_pred}, Gender: {gender_pred}")
                except Exception as df_error:
                    log.error(f"DeepFace failed for {img_file}: {df_error}")
                    age_pred = random.randint(18, 80)
                    gender_pred = random.choice(['Male', 'Female'])
                    log.info(f"Fallback values -> Age: {age_pred}, Gender: {gender_pred}")

                # -------------------------------
                # Save record
                # -------------------------------
                processed_images.append({
                    'file_name': img_file,
                    'pixels': ' '.join(map(str, pixels_flat)),
                    'age': age_pred,
                    'gender': gender_pred,
                    'emotion': emotion_label,
                    'split': split_name
                })

            except Exception as img_error:
                log.error(f"Error processing image {img_path}: {img_error}")


df = pd.DataFrame(processed_images, columns=['file_name', 'pixels', 'age', 'gender', 'emotion', 'split'])
df.to_csv(OUTPUT_FILE, index=False)

log.info(f"Processing complete. Total images: {len(df)}")
log.info(f"Split distribution:\n{df['split'].value_counts()}")
