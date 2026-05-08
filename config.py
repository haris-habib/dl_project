from pathlib import Path

ROOT_DIR = Path(__file__).parent
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CHECKPOINT_DIR = ROOT_DIR / "checkpoints"
LOG_DIR = ROOT_DIR / "logs"

# Data
MODALITIES = ["flair", "t1", "t1ce", "t2"]
IN_CHANNELS = 4
NUM_CLASSES = 3
CLASS_NAMES = ["WT", "TC", "ET"]
TUMOR_MIN_VOXELS = 200  # min foreground voxels per axial slice to include it

# Split
TRAIN_RATIO = 0.8
SEED = 42

# DataLoader — use 0 workers on Windows to avoid multiprocessing issues
BATCH_SIZE = 2
NUM_WORKERS = 0
PIN_MEMORY = True

# Training
LR = 1e-4
NUM_EPOCHS = 2
WEIGHT_DECAY = 1e-5
LR_PATIENCE = 5
LR_FACTOR = 0.5
GRAD_CLIP = 1.0

# U-Net
UNET_FEATURES = [16,32,64]
