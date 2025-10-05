import os
import pandas as pd

# Obter o diretório base do projeto
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Parâmetros para geração das visões
LOCAL_VIEW_BINS = 201
GLOBAL_VIEW_BINS = 1001

# Caminhos de arquivos (usando caminhos absolutos)
TRAINING_DATASET_FILE = os.path.join(BASE_DIR, 'data', 'training_dataset.npz')
MODEL_SAVE_PATH = os.path.join(BASE_DIR, 'models', 'hyperion_model.h5')
DB_FILE = os.path.join(BASE_DIR, 'database', 'hyperion.db')

# URLs dos catálogos
KOI_URL = "data/kepler_koi.csv"
TOI_URL = "data/tess_toi.csv"

# Parâmetros de Treinamento
NUM_CLASSES = 2  # CONFIRMED vs FALSE POSITIVE
EPOCHS = 30
BATCH_SIZE = 32
