#!/usr/bin/env python
# coding: utf-8

# In[5]:


# Data Processing
import pandas as pd
import numpy as np
import os

# Image Processing
import cv2
from PIL import Image

# Machine Learning
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    roc_auc_score
)

# Deep Learning
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Utilities
!pip install -q kaggle


# In[6]:


print("=" * 70)
print("📥 KAGGLE AUTHENTICATION & DATASET DOWNLOAD")
print("=" * 70)

from google.colab import files

# Check if Kaggle credentials exist
if not os.path.exists('kaggle.json') and not os.path.exists('/root/.kaggle/kaggle.json'):
    print("\n📤 Please upload your kaggle.json file...")
    files.upload()
else:
    print("✅ Kaggle credentials found!")

# Setup Kaggle configuration
!mkdir -p ~/.kaggle
!cp kaggle.json ~/.kaggle/ 2>/dev/null || true
!chmod 600 ~/.kaggle/kaggle.json 2>/dev/null || true

# Download dataset (skip if already exists)
if not os.path.exists('ocular-disease-recognition-odir5k.zip') and not os.path.exists('odir_data'):
    print("\n⏳ Downloading ODIR-5K dataset (this may take a few minutes)...")
    !kaggle datasets download -d andrewmvd/ocular-disease-recognition-odir5k
    print("✅ Download complete!")
else:
    print("✅ Dataset already exists, skipping download.")

# Unzip dataset
if not os.path.exists('odir_data'):
    print("\n⏳ Extracting dataset...")
    !unzip -q ocular-disease-recognition-odir5k.zip -d odir_data
    print("✅ Extraction complete!")
else:
    print("✅ Dataset already extracted.")

# In[7]:


# ============ CONFIGURATION ============
# Image Processing Settings
IMG_SIZE = (300, 300)
TARGET_SIZE = (300, 300)
BATCH_SIZE = 24

# Model Training Settings
EPOCHS = 10
TRAIN_TEST_SPLIT = 0.2
RANDOM_STATE = 42

# Disease Classes (8 conditions in ODIR-5K)
CLASS_NAMES = [
    'Normal',        # N - Healthy eye
    'Diabetes',      # D - Diabetic retinopathy
    'Glaucoma',      # G - Glaucomatous optic neuropathy
    'Cataract',      # C - Cataract
    'AMD',           # A - Age-related macular degeneration
    'Hypertension',  # H - Hypertensive retinopathy
    'Myopia',        # M - High myopia
    'Other'          # O - Other pathologies
]

NUM_CLASSES = len(CLASS_NAMES)
LABEL_COLS = ['N', 'D', 'G', 'C', 'A', 'H', 'M', 'O']

# In[8]:


def apply_clahe_rgb(img):
    """Apply CLAHE enhancement to an RGB fundus image."""
    # Dacă imaginea este float32 (0-1), o convertim temporar la uint8 (0-255)
    if img.dtype != np.uint8:
        img = (img * 255).astype(np.uint8)

    # Conversie în Lab
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)

    # Aplicăm CLAHE pe canalul L
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    cl = clahe.apply(l)

    # Recombinăm
    limg = cv2.merge((cl, a, b))
    final_img = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)

    return final_img


def apply_advanced_preprocessing(img):
    """
    Step 3 – Cutout Augmentation
    Applies CLAHE then randomly masks a 50x50 region (Cutout) to force the
    model to learn multiple features rather than relying on a single dominant
    region (e.g., optic nerve only). Applied ~50 % of the time during training.
    EfficientNet expects float32 in [0, 255] — do NOT divide by 255 here.
    """
    # Apply existing CLAHE enhancement
    img = apply_clahe_rgb(img)

    # Apply Cutout: randomly mask a 50×50 square with black pixels
    if np.random.rand() > 0.5:
        h, w, _ = img.shape
        img = img.astype('uint8')

        # Random top-left corner (ensure patch stays within image bounds)
        y = np.random.randint(0, max(h - 50, 1))
        x = np.random.randint(0, max(w - 50, 1))

        # Mask with zeros
        img[y:y+50, x:x+50, :] = 0

    return img.astype('float32')  # EfficientNet expects float32 [0, 255]


# In[13]:


# ══════════════════════════════════════════════════════════════════════════════
# OFFLINE CLAHE PREPROCESSING  (run once — saves preprocessed images to disk)
# After running this cell, training never does CLAHE at runtime → CPU freed up.
# ══════════════════════════════════════════════════════════════════════════════
import os, cv2
from tqdm import tqdm

PREPROC_DIR = 'odir_data/preprocessed_images'
os.makedirs(PREPROC_DIR, exist_ok=True)

def preprocess_and_save(src_path, dst_path):
    """Apply CLAHE to one image and save. Skip if already done."""
    if os.path.exists(dst_path):
        return 'skip'
    img = cv2.imread(src_path)
    if img is None:
        return 'error'
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_clahe = apply_clahe_rgb(img_rgb).astype('uint8')
    img_bgr = cv2.cvtColor(img_clahe, cv2.COLOR_RGB2BGR)
    cv2.imwrite(dst_path, img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return 'done'

if 'final_df' not in dir():
    print("⚠️  Run the data-loading cell first (final_df not found).")
else:
    all_paths = final_df['filename'].unique().tolist()
    print(f"Processing {len(all_paths)} unique images → {PREPROC_DIR}")
    done = skipped = errors = 0
    for src in tqdm(all_paths, unit='img'):
        fname = os.path.basename(src)
        result = preprocess_and_save(src, os.path.join(PREPROC_DIR, fname))
        if result == 'done':    done    += 1
        elif result == 'skip':  skipped += 1
        else:                   errors  += 1
    print(f"\n✓ Done: {done} processed | {skipped} already existed | {errors} errors")

    # ── Remap filename columns to point at preprocessed images ────────────────
    def remap(df):
        df = df.copy()
        df['filename'] = df['filename'].apply(
            lambda p: os.path.join(PREPROC_DIR, os.path.basename(p))
        )
        return df

    train_df  = remap(train_df)
    val_df    = remap(val_df)
    final_df  = remap(final_df)
    print("✓ Filenames updated to preprocessed_images/ in train_df & val_df")


# In[10]:


def load_and_preprocess_image(image_path, target_size=(300, 300)):
    """
    Loads and preprocesses a fundus image for inference.

    FIX C4: No silent try/except fallback — exceptions propagate immediately
             so medical operators see the real error, never a black-image prediction.
    FIX C2: Image stays in [0, 255] float32.
             EfficientNetB3 includes internal rescaling layers — dividing by 255
             here would cause train/inference mismatch and random predictions.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(
            f"[IMAGING ERROR] Cannot read image (file missing or corrupted): '{image_path}'\n"
            f"Do NOT fall back to a black image — this is a medical system."
        )
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, target_size)
    img = img.astype('float32')   # Stays in [0, 255] — EfficientNet normalises internally
    return img


# In[11]:


from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras import layers, models

def build_transfer_learning_model(input_shape, num_classes):
    # Folosim EfficientNetB0 pentru a detecta detalii fine medicale
    base_model = EfficientNetB3(weights='imagenet', include_top=False, input_shape=input_shape)
    base_model.trainable = False # Înghețăm straturile de bază la început

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        layers.Dropout(0.5), # Previne supra-învățarea (overfitting)
        # Esențial: sigmoid pentru multi-label (ODIR-5K)
        layers.Dense(num_classes, activation='sigmoid')
    ])
    return model

# In[12]:


from sklearn.model_selection import GroupShuffleSplit

print("Finding CSV and Images...")

# ── 1. Find CSV ───────────────────────────────────────────────────────────────
# CSV is always at odir_data/full_df.csv (confirmed from file structure)
csv_path = 'odir_data/full_df.csv'
if not os.path.exists(csv_path):
    # Fallback: walk to find any .csv
    for root, dirs, files in os.walk('odir_data'):
        for file in files:
            if file.endswith('.csv'):
                csv_path = os.path.join(root, file)
                break
        if csv_path:
            break

df_full = pd.read_csv(csv_path)
print(f"✓ Loaded {len(df_full)} patient records from {csv_path}")
print(f"  Columns: {df_full.columns.tolist()}")

# ── 2. Image Directory ────────────────────────────────────────────────────────
# IMPORTANT: Must use "Training Images", NOT "Testing Images".
# os.walk picks Testing Images first (alphabetical order) — that caused 0 records.
TRAINING_IMAGES_DIR = 'odir_data/ODIR-5K/ODIR-5K/Training Images'

if os.path.isdir(TRAINING_IMAGES_DIR):
    image_dir = TRAINING_IMAGES_DIR
else:
    # Fallback: search for a folder whose name contains 'training'
    image_dir = None
    for current_root, dirs, files_in_dir in os.walk('odir_data'):
        if 'training' in current_root.lower():
            imgs = [f for f in files_in_dir if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
            if imgs:
                image_dir = current_root
                break
    if image_dir is None:
        raise RuntimeError("❌ Training Images folder not found! Check your dataset structure.")

print(f"✓ Training images folder: {image_dir}")

# Detect the correct column names for left/right eye filenames
# ODIR-5K uses 'Left-Fundus' / 'Right-Fundus' but guard against variants
left_col  = next((c for c in df_full.columns if 'left'  in c.lower() and 'fundus' in c.lower()), None)
right_col = next((c for c in df_full.columns if 'right' in c.lower() and 'fundus' in c.lower()), None)
id_col    = next((c for c in df_full.columns if c.lower() in ('id', 'patient_id', 'patient id')), None)

print(f"  Left-eye column  : {left_col}")
print(f"  Right-eye column : {right_col}")
print(f"  ID column        : {id_col}")

print("\n" + "=" * 70)
print("STEP 2: PREPARING DATASET (Patient-Level Split — no data leakage)")
print("=" * 70)

# ── 3. Build records — include patient_id for group split ─────────────────────
data_records = []
missing_files = 0

for idx, row in df_full.iterrows():
    patient_id = row[id_col] if id_col else idx
    labels = [row[col] for col in LABEL_COLS]

    # Left eye
    if left_col and pd.notna(row[left_col]):
        left_path = os.path.join(image_dir, str(row[left_col]).strip())
        if os.path.exists(left_path):
            record = {'filename': left_path, 'eye': 'LEFT', 'patient_id': patient_id}
            for i, col in enumerate(LABEL_COLS):
                record[col] = labels[i]
            data_records.append(record)
        else:
            missing_files += 1

    # Right eye
    if right_col and pd.notna(row[right_col]):
        right_path = os.path.join(image_dir, str(row[right_col]).strip())
        if os.path.exists(right_path):
            record = {'filename': right_path, 'eye': 'RIGHT', 'patient_id': patient_id}
            for i, col in enumerate(LABEL_COLS):
                record[col] = labels[i]
            data_records.append(record)
        else:
            missing_files += 1

final_df = pd.DataFrame(data_records)
print(f"✓ Prepared {len(final_df)} eye images from {len(df_full)} patients")
if missing_files > 0:
    print(f"  ⚠️  {missing_files} image paths from CSV not found on disk (skipped)")
if len(final_df) == 0:
    raise RuntimeError(
        "❌ Zero images loaded!\n"
        f"   CSV left col='{left_col}', right col='{right_col}'\n"
        f"   image_dir='{image_dir}'\n"
        f"   First CSV row: {df_full.iloc[0].to_dict()}"
    )

# ── 4. FIX C1: PATIENT-LEVEL SPLIT (prevents data leakage) ───────────────────
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
groups = final_df['patient_id'].values
train_idx, val_idx = next(gss.split(final_df, groups=groups))

train_df = final_df.iloc[train_idx].reset_index(drop=True)
val_df   = final_df.iloc[val_idx].reset_index(drop=True)

# ── 5. Anti-leakage assertion ─────────────────────────────────────────────────
common_patients = set(train_df['patient_id']) & set(val_df['patient_id'])
assert len(common_patients) == 0, (
    f"🚨 DATA LEAKAGE DETECTED: {len(common_patients)} patients appear in both "
    f"train and val sets! Aborting."
)

print(f"  - Train patients : {train_df['patient_id'].nunique():5d} → {len(train_df):5d} images")
print(f"  - Val   patients : {val_df['patient_id'].nunique():5d} → {len(val_df):5d} images")
print(f"  - Overlap check  : ✓ 0 patients in common (no leakage)")
print(f"  - Class distribution (train):")
for class_name, col in zip(CLASS_NAMES, LABEL_COLS):
    pos_count = (train_df[col] == 1).sum()
    print(f"    • {class_name:15}: {pos_count:5} positive cases")


# In[ ]:


print("=" * 70)
print("STEP 1: LOCATING DATA FILES")
print("=" * 70)

# Find the CSV file
csv_path = None
for root, dirs, files in os.walk('odir_data'):
    for file in files:
        if file.endswith('.csv'):
            csv_path = os.path.join(root, file)
            break
    if csv_path:
        break

if not csv_path:
    print("❌ CSV file not found!")
    print("   Please ensure the dataset structure is correct.")
else:
    print(f"✓ CSV found: {csv_path}")

    # Load the dataset
    df_full = pd.read_csv(csv_path)
    print(f"✓ Loaded {len(df_full)} patient records")

    # Find image directory
    image_dir = None
    for current_root, dirs, files_in_dir in os.walk('odir_data'):
        if any(f.lower().endswith(('.jpg', '.png', '.jpeg')) for f in files_in_dir):
            image_dir = current_root
            break

    if not image_dir:
        print("❌ Image directory not found!")
        print("   Please check the dataset structure.")
    else:
        print(f"✓ Images found in: {image_dir}")

        print("\n" + "=" * 70)
        print("STEP 2: PREPARING DATASET")
        print("=" * 70)

        # Prepare data with both left and right eye images
        data_records = []

        for idx, row in df_full.iterrows():
            labels = [row[col] for col in LABEL_COLS]

            # Process left eye
            if 'Left-Fundus' in row and pd.notna(row['Left-Fundus']):
                left_path = os.path.join(image_dir, row['Left-Fundus'])
                if os.path.exists(left_path):
                    record = {'filename': left_path, 'eye': 'LEFT'}
                    for i, col in enumerate(LABEL_COLS):
                        record[col] = labels[i]
                    data_records.append(record)

            # Process right eye
            if 'Right-Fundus' in row and pd.notna(row['Right-Fundus']):
                right_path = os.path.join(image_dir, row['Right-Fundus'])
                if os.path.exists(right_path):
                    record = {'filename': right_path, 'eye': 'RIGHT'}
                    for i, col in enumerate(LABEL_COLS):
                        record[col] = labels[i]
                    data_records.append(record)

        # Create final dataframe
        final_df = pd.DataFrame(data_records)
        print(f"✓ Prepared {len(final_df)} eye images from {len(df_full)} patients")

        # Split into training and validation
        train_df, val_df = train_test_split(
            final_df,
            test_size=0.2,
            random_state=42
        )

        print(f"  - Training set: {len(train_df)} images")
        print(f"  - Validation set: {len(val_df)} images")
        print(f"  - Class distribution check:")
        for class_name, col in zip(CLASS_NAMES, LABEL_COLS):
            pos_count = (train_df[col] == 1).sum()
            print(f"    • {class_name:15}: {pos_count:5} positive cases")

# In[ ]:


from sklearn.model_selection import GroupShuffleSplit

print("Finding CSV and Images...")

# ── 1. Find CSV ───────────────────────────────────────────────────────────────
# CSV is always at odir_data/full_df.csv (confirmed from file structure)
csv_path = 'odir_data/full_df.csv'
if not os.path.exists(csv_path):
    # Fallback: walk to find any .csv
    for root, dirs, files in os.walk('odir_data'):
        for file in files:
            if file.endswith('.csv'):
                csv_path = os.path.join(root, file)
                break
        if csv_path:
            break

df_full = pd.read_csv(csv_path)
print(f"✓ Loaded {len(df_full)} patient records from {csv_path}")
print(f"  Columns: {df_full.columns.tolist()}")

# ── 2. Image Directory ────────────────────────────────────────────────────────
# IMPORTANT: Must use "Training Images", NOT "Testing Images".
# os.walk picks Testing Images first (alphabetical order) — that caused 0 records.
TRAINING_IMAGES_DIR = 'odir_data/ODIR-5K/ODIR-5K/Training Images'

if os.path.isdir(TRAINING_IMAGES_DIR):
    image_dir = TRAINING_IMAGES_DIR
else:
    # Fallback: search for a folder whose name contains 'training'
    image_dir = None
    for current_root, dirs, files_in_dir in os.walk('odir_data'):
        if 'training' in current_root.lower():
            imgs = [f for f in files_in_dir if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
            if imgs:
                image_dir = current_root
                break
    if image_dir is None:
        raise RuntimeError("❌ Training Images folder not found! Check your dataset structure.")

print(f"✓ Training images folder: {image_dir}")

# Detect the correct column names for left/right eye filenames
# ODIR-5K uses 'Left-Fundus' / 'Right-Fundus' but guard against variants
left_col  = next((c for c in df_full.columns if 'left'  in c.lower() and 'fundus' in c.lower()), None)
right_col = next((c for c in df_full.columns if 'right' in c.lower() and 'fundus' in c.lower()), None)
id_col    = next((c for c in df_full.columns if c.lower() in ('id', 'patient_id', 'patient id')), None)

print(f"  Left-eye column  : {left_col}")
print(f"  Right-eye column : {right_col}")
print(f"  ID column        : {id_col}")

print("\n" + "=" * 70)
print("STEP 2: PREPARING DATASET (Patient-Level Split — no data leakage)")
print("=" * 70)

# ── 3. Build records — include patient_id for group split ─────────────────────
data_records = []
missing_files = 0

for idx, row in df_full.iterrows():
    patient_id = row[id_col] if id_col else idx
    labels = [row[col] for col in LABEL_COLS]

    # Left eye
    if left_col and pd.notna(row[left_col]):
        left_path = os.path.join(image_dir, str(row[left_col]).strip())
        if os.path.exists(left_path):
            record = {'filename': left_path, 'eye': 'LEFT', 'patient_id': patient_id}
            for i, col in enumerate(LABEL_COLS):
                record[col] = labels[i]
            data_records.append(record)
        else:
            missing_files += 1

    # Right eye
    if right_col and pd.notna(row[right_col]):
        right_path = os.path.join(image_dir, str(row[right_col]).strip())
        if os.path.exists(right_path):
            record = {'filename': right_path, 'eye': 'RIGHT', 'patient_id': patient_id}
            for i, col in enumerate(LABEL_COLS):
                record[col] = labels[i]
            data_records.append(record)
        else:
            missing_files += 1

final_df = pd.DataFrame(data_records)
print(f"✓ Prepared {len(final_df)} eye images from {len(df_full)} patients")
if missing_files > 0:
    print(f"  ⚠️  {missing_files} image paths from CSV not found on disk (skipped)")
if len(final_df) == 0:
    raise RuntimeError(
        "❌ Zero images loaded!\n"
        f"   CSV left col='{left_col}', right col='{right_col}'\n"
        f"   image_dir='{image_dir}'\n"
        f"   First CSV row: {df_full.iloc[0].to_dict()}"
    )

# ── 4. FIX C1: PATIENT-LEVEL SPLIT (prevents data leakage) ───────────────────
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
groups = final_df['patient_id'].values
train_idx, val_idx = next(gss.split(final_df, groups=groups))

train_df = final_df.iloc[train_idx].reset_index(drop=True)
val_df   = final_df.iloc[val_idx].reset_index(drop=True)

# ── 5. Anti-leakage assertion ─────────────────────────────────────────────────
common_patients = set(train_df['patient_id']) & set(val_df['patient_id'])
assert len(common_patients) == 0, (
    f"🚨 DATA LEAKAGE DETECTED: {len(common_patients)} patients appear in both "
    f"train and val sets! Aborting."
)

print(f"  - Train patients : {train_df['patient_id'].nunique():5d} → {len(train_df):5d} images")
print(f"  - Val   patients : {val_df['patient_id'].nunique():5d} → {len(val_df):5d} images")
print(f"  - Overlap check  : ✓ 0 patients in common (no leakage)")
print(f"  - Class distribution (train):")
for class_name, col in zip(CLASS_NAMES, LABEL_COLS):
    pos_count = (train_df[col] == 1).sum()
    print(f"    • {class_name:15}: {pos_count:5} positive cases")


# In[ ]:


import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint, CSVLogger
from sklearn.utils import resample
import numpy as np

# ── Step 1: Focal Loss cu pondere per-clasă ───────────────────────────────────
def focal_loss_per_class(gamma=2.0, alpha=0.25):
    """
    Focal Loss standard.
    Folosim alpha=0.25 global pentru o stabilitate mai mare. O ponderare extrema
    duce la predicții de 1.0 constant pentru clasele rare (precision 0).
    """
    def loss_fn(y_true, y_pred):
        y_true  = tf.cast(y_true, tf.float32)
        epsilon = tf.keras.backend.epsilon()
        y_pred  = tf.clip_by_value(y_pred, epsilon, 1.0 - epsilon)

        bce   = -(y_true * tf.math.log(y_pred)
                  + (1.0 - y_true) * tf.math.log(1.0 - y_pred))
        pt    = y_true * y_pred + (1.0 - y_true) * (1.0 - y_pred)
        alpha_w = y_true * alpha + (1.0 - y_true) * (1.0 - alpha)

        focal = alpha_w * tf.pow(1.0 - pt, gamma) * bce
        # Avem grija sa facem reduce pe ultima dimensiune pentru compatibilitate cu keras metrics
        return tf.reduce_mean(focal, axis=-1)

    loss_fn.__name__ = 'focal_loss_per_class'
    return loss_fn

loss_fn = focal_loss_per_class(gamma=2.0, alpha=0.25)
print('✓ Focal Loss standard configurat (gamma=2.0, alpha=0.25)')


# ── Step 2: Functii ajutatoare (Pastrate pentru referinta) ───────────────────
def upsample_minority_classes(df, target_cols):
    main_df = df.copy()
    parts   = [main_df]
    for col in ['H', 'M', 'A', 'C', 'G']:
        cls = main_df[main_df[col] == 1]
        if len(cls) == 0:
            continue
        parts.append(resample(cls, replace=True, n_samples=len(cls) * 3, random_state=42))
    return pd.concat(parts).sample(frac=1, random_state=42).reset_index(drop=True)

def compute_sample_weights(df, label_cols):
    labels     = df[label_cols].values.astype('float32')
    class_freq = labels.mean(axis=0) + 1e-6
    inv_freq   = 1.0 / class_freq
    sample_w   = labels @ inv_freq          
    sample_w   = sample_w / sample_w.max() 
    return sample_w.tolist()


# ── Step 3: tf.data pipeline extins (Corectat: Doar Augmentari) ──────────────
AUTOTUNE = tf.data.AUTOTUNE

def apply_cutout_tf(img):
    """Cutout: zero out a random 60x60 patch. Pure TF ops — runs on GPU."""
    h, w = TARGET_SIZE
    size = 60
    def do_cutout(img):
        y  = tf.random.uniform((), 0, h - size, dtype=tf.int32)
        x  = tf.random.uniform((), 0, w - size, dtype=tf.int32)
        iy = tf.range(y, y + size)
        ix = tf.range(x, x + size)
        yy, xx = tf.meshgrid(iy, ix, indexing='ij')
        indices = tf.stack([tf.reshape(yy, [-1]), tf.reshape(xx, [-1])], axis=1)
        updates = tf.zeros([size * size, 3], dtype=tf.float32)
        return tf.tensor_scatter_nd_update(img, indices, updates)
    return tf.cond(tf.random.uniform(()) > 0.5, lambda: do_cutout(img), lambda: img)

def load_image(filename, label):
    """Read JPEG -> float32 [0, 255].  EfficientNet normalises internally."""
    raw = tf.io.read_file(filename)
    img = tf.image.decode_jpeg(raw, channels=3)
    img = tf.image.resize(img, TARGET_SIZE)
    return img, label

def augment_train(img, label):
    """
    Augmentari pentru ODIR-5K:
    FĂRĂ distorsiuni de Hue/Saturation pentru a proteja patologiile oculare.
    """
    # Flip-uri
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_flip_up_down(img)

    # Rotatii 90deg / 180deg / 270deg
    k = tf.random.uniform((), minval=0, maxval=4, dtype=tf.int32)
    img = tf.image.rot90(img, k=k)

    # Contrast si luminozitate
    img = tf.image.random_contrast(img, lower=0.7, upper=1.3)
    img = tf.image.random_brightness(img, max_delta=51.0)   # +-20% din 255
    img = tf.clip_by_value(img, 0.0, 255.0)

    # Zoom (random crop + resize)
    crop_h = tf.random.uniform((), int(TARGET_SIZE[0] * 0.8), TARGET_SIZE[0] + 1, dtype=tf.int32)
    crop_w = tf.random.uniform((), int(TARGET_SIZE[1] * 0.8), TARGET_SIZE[1] + 1, dtype=tf.int32)
    img    = tf.image.random_crop(img, [crop_h, crop_w, 3])
    img    = tf.image.resize(img, TARGET_SIZE)

    # Cutout
    img = apply_cutout_tf(img)
    img = tf.clip_by_value(img, 0.0, 255.0)
    return img, label

def make_tf_dataset(df, training=True):
    """
    La antrenare: Doar augmentari pozitive.
    Focal loss tratează dezechilibrul claselor direct din batch, 
    pentru o calibrare realista.
    """
    filenames = df['filename'].values.tolist()
    labels    = df[LABEL_COLS].values.astype('float32').tolist()

    if training:
        ds = tf.data.Dataset.from_tensor_slices((filenames, labels))
        ds = ds.shuffle(buffer_size=len(df), reshuffle_each_iteration=True)
        ds = ds.map(lambda f, l: load_image(f, l), num_parallel_calls=AUTOTUNE)
        ds = ds.map(augment_train, num_parallel_calls=AUTOTUNE)
    else:
        ds = tf.data.Dataset.from_tensor_slices((filenames, labels))
        ds = ds.map(load_image, num_parallel_calls=AUTOTUNE)

    ds = ds.batch(BATCH_SIZE, drop_remainder=training)
    ds = ds.prefetch(AUTOTUNE)
    return ds


# ── Executia Train Pipeline ──────────────────────────────────────────────────
if 'train_df' in locals():
    print('\n' + '=' * 70)
    print('STEP 3: tf.data PIPELINES (Fără Alterarea Distribuției)')
    print('=' * 70)
    
    print(f'  Training size  : {len(train_df)}')
    for class_name, col in zip(CLASS_NAMES, LABEL_COLS):
        print(f'    • {class_name:15}: {(train_df[col]==1).sum():5} positive cases')
        
    train_ds = make_tf_dataset(train_df, training=True).repeat()  
    val_ds   = make_tf_dataset(val_df, training=False)
    print('\n✓ tf.data pipelines gata (Augmentari pozitive + GPU prefetch)')

    print('\n' + '=' * 70)
    print('STEP 4 & 5a: WARM-UP (Stabilizarea capătului rețelei)')
    print('=' * 70)
    
    steps_per_epoch = len(train_df) // BATCH_SIZE  
    validation_steps = len(val_df) // BATCH_SIZE

    model = build_transfer_learning_model((300, 300, 3), NUM_CLASSES)
    base_model = model.layers[0]
    
    # FAZA 1: Înghețăm complet modelul pre-antrenat
    base_model.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=loss_fn,
        metrics=[
            tf.keras.metrics.AUC(name='auc', multi_label=True),
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall')
        ]
    )

    print("-> Antrenăm clasificatoarele noi adăugate (5 epoci)...")
    history_warmup = model.fit(
        train_ds,
        epochs=5,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_ds,
        validation_steps=validation_steps,
        verbose=1
    )

    print('\n' + '=' * 70)
    print('STEP 5b: FINE-TUNING (Deblocare 30 straturi + Freeze BatchNormalization)')
    print('=' * 70)

    # FAZA 2: Deblocăm base_model, dar re-înghețăm primele straturi
    base_model.trainable = True
    for layer in base_model.layers[:-30]:
        layer.trainable = False
        
    # PENTRU ULTIMELE 30 STRATURI: Înghețăm strict straturile de BatchNormalization!
    for layer in base_model.layers[-30:]:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss=loss_fn,
        metrics=[
            tf.keras.metrics.AUC(name='auc', multi_label=True),
            tf.keras.metrics.Precision(name='precision'),
            tf.keras.metrics.Recall(name='recall')
        ]
    )

    # Adaugam callbcaks-urile tale cu salvarea din 5 in 5
    callbacks = [
        EarlyStopping(monitor='val_auc', mode='max', patience=8,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=4,
                          min_lr=1e-7, verbose=1),
        CSVLogger('istoric_antrenare.csv', separator=',', append=True),
        ModelCheckpoint(
            filepath='odir_model_epoca_{epoch:02d}.keras',
            save_best_only=False,
            save_freq=5 * steps_per_epoch,  # <--- Aici e trucul din 5 in 5
            verbose=1
        )
    ]

    print("-> Începem fine-tuning-ul de precizie (20 epoci)...")
    history_finetune = model.fit(
        train_ds,
        epochs=20,
        steps_per_epoch=steps_per_epoch,
        validation_data=val_ds,
        validation_steps=validation_steps,
        callbacks=callbacks,
        verbose=1
    )

    model.save('odir_best_model.keras')
    print("\n✓ Best model saved as 'odir_best_model.keras'")


# In[ ]:


# Aceasta celula este ALTERNATIVA la evaluarea din Cell 12.
# Foloseste val_ds (tf.data) in loc de val_gen (ImageDataGenerator).

from sklearn.metrics import classification_report
import numpy as np

print('\n' + '=' * 70)
print('QUICK VALIDATION CHECK (prag global 0.25)')
print('=' * 70)

y_pp, y_tt = [], []
for imgs_b, lbl_b in val_ds:
    y_pp.append(model.predict(imgs_b, verbose=0))
    y_tt.append(lbl_b.numpy())

y_pred_probs = np.concatenate(y_pp, axis=0)
y_true       = np.concatenate(y_tt, axis=0)
y_pred       = (y_pred_probs > 0.25).astype(int)

print('\nDETAILED CLASSIFICATION REPORT (prag global 0.25):')
print(classification_report(y_true, y_pred, target_names=LABEL_COLS, digits=4, zero_division=0))
print('Rulati Cell 12 pentru evaluare completa cu praguri per-clasa.')


# In[ ]:


model.save('odir_best_model.keras')

# In[15]:


from sklearn.metrics import precision_recall_curve

print('\n' + '=' * 70)
print('STEP 6: MODEL EVALUATION & VISUALIZATION')
print('=' * 70)

# ── Plot training history ─────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].plot(history.history['auc'],     label='Training AUC', linewidth=2)
axes[0].plot(history.history['val_auc'], label='Validation AUC', linewidth=2)
axes[0].set_xlabel('Epoch', fontsize=12)
axes[0].set_ylabel('AUC', fontsize=12)
axes[0].set_title('Model AUC Over Epochs', fontsize=14, fontweight='bold')
axes[0].legend(fontsize=11)
axes[0].grid(True, alpha=0.3)

axes[1].plot(history.history['loss'],     label='Training Loss', linewidth=2)
axes[1].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
axes[1].set_xlabel('Epoch', fontsize=12)
axes[1].set_ylabel('Loss', fontsize=12)
axes[1].set_title('Model Loss Over Epochs', fontsize=14, fontweight='bold')
axes[1].legend(fontsize=11)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
plt.show()
print('✓ Training curves saved')


# ── Predictii pe setul de validare ───────────────────────────────────────────
print('\n⏳ Generating predictions on validation set...')

y_pred_probs_list, y_true_list = [], []
for imgs_batch, labels_batch in val_ds:
    y_pred_probs_list.append(model.predict(imgs_batch, verbose=0))
    y_true_list.append(labels_batch.numpy())

y_pred_probs = np.concatenate(y_pred_probs_list, axis=0)   # (N, 8)
y_true       = np.concatenate(y_true_list,       axis=0)   # (N, 8)


# ── Prag de decizie per-clasa: cautare automata maximizand F2 ────────────────
print('\n' + '=' * 70)
print('STEP 6a: PER-CLASS THRESHOLD SEARCH (max F2)')
print('=' * 70)

# Praguri manuale de rezerva — folosite daca PR curve esueaza
MANUAL_THRESHOLDS = {
    'N': 0.50, 'D': 0.35, 'G': 0.25, 'C': 0.25,
    'A': 0.20, 'H': 0.15, 'M': 0.20, 'O': 0.25
}

optimal_thresholds = {}
for i, col in enumerate(LABEL_COLS):
    positives = int(y_true[:, i].sum())
    if positives < 5:
        optimal_thresholds[col] = MANUAL_THRESHOLDS.get(col, 0.3)
        print(f'  {col} ({CLASS_NAMES[i]:15}): prea putine exemple => fallback {optimal_thresholds[col]:.2f}')
        continue

    prec, rec, thresholds = precision_recall_curve(y_true[:, i], y_pred_probs[:, i])
    f1_scores   = 2 * prec * rec / (prec + rec + 1e-8)
    valid       = np.where(prec[:-1] >= 0.40)[0]
    best_idx    = int(valid[-1]) if len(valid) > 0 else int(np.argmax(f1_scores[:-1]))
    best_thresh = float(thresholds[best_idx])
    best_f1     = float(f1_scores[best_idx])

    # Sanity check: prag intre 0.05 si 0.95
    if best_thresh < 0.05 or best_thresh > 0.95:
        print(f'  {col} ({CLASS_NAMES[i]:15}): prag automat ({best_thresh:.3f}) neplauzibil '
              f'=> fallback {MANUAL_THRESHOLDS.get(col, 0.3)}')
        best_thresh = MANUAL_THRESHOLDS.get(col, 0.3)

    optimal_thresholds[col] = best_thresh
    print(f'  {col} ({CLASS_NAMES[i]:15}): prag = {best_thresh:.3f}  '
          f'(F1={best_f1:.3f}, Prec={prec[best_idx]:.3f}, Rec={rec[best_idx]:.3f})')

thresh_array = np.array([optimal_thresholds[c] for c in LABEL_COLS])
print(f'\n✓ Praguri finale: {dict(zip(LABEL_COLS, thresh_array.round(3)))}')


# ── Clasificare cu praguri per-clasa ─────────────────────────────────────────
y_pred_binary = (y_pred_probs > thresh_array).astype(int)

print('\n' + '=' * 70)
print('CLASSIFICATION METRICS (cu praguri per-clasa)')
print('=' * 70)
print(classification_report(
    y_true, y_pred_binary,
    target_names=CLASS_NAMES,
    zero_division=0
))


# ── Confusion matrices ────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
axes = axes.flatten()

for idx, class_name in enumerate(CLASS_NAMES):
    cm = confusion_matrix(y_true[:, idx], y_pred_binary[:, idx])
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
        cbar_kws={'label': 'Count'}
    )
    axes[idx].set_title(
        f'{class_name} (prag={thresh_array[idx]:.2f})\n'
        f'TP={cm[1,1]}, FN={cm[1,0]}, FP={cm[0,1]}, TN={cm[0,0]}'
    )
    axes[idx].set_ylabel('True Label')
    axes[idx].set_xlabel('Predicted Label')

plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.show()
print('✓ Evaluation complete')

