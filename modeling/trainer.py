import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import logging
from modeling.architectures import build_advanced_model
from config import TRAINING_DATASET_FILE, MODEL_SAVE_PATH, NUM_CLASSES, EPOCHS, BATCH_SIZE

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_dataset(path):
    logging.info(f"Carregando dataset de {path}...")
    with np.load(path) as data:
        X_local = data['X_local']
        X_global = data['X_global']
        y = data['y']
        X_local = np.expand_dims(X_local, axis=-1)
        X_global = np.expand_dims(X_global, axis=-1)
    return X_local, X_global, y

def main():
    X_local, X_global, y = load_dataset(TRAINING_DATASET_FILE)
    logging.info("Dividindo os dados...")
    X_local_train, X_local_test, X_global_train, X_global_test, y_train, y_test = train_test_split(
        X_local, X_global, y, test_size=0.2, random_state=42, stratify=y)
    model = build_advanced_model(X_local_train.shape[1:], X_global_train.shape[1:], num_classes=NUM_CLASSES)
    model.summary()
    checkpoint_cb = keras.callbacks.ModelCheckpoint(MODEL_SAVE_PATH, save_best_only=True, monitor='val_accuracy')
    early_stopping_cb = keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor='val_loss')
    logging.info("Iniciando o treinamento...")
    model.fit(
        x=[X_local_train, X_global_train], y=y_train,
        epochs=EPOCHS, batch_size=BATCH_SIZE,
        validation_split=0.2,
        callbacks=[checkpoint_cb, early_stopping_cb]
    )
    logging.info("Avaliando no conjunto de teste...")
    best_model = keras.models.load_model(MODEL_SAVE_PATH)
    y_pred_proba = best_model.predict([X_local_test, X_global_test])
    y_pred = np.argmax(y_pred_proba, axis=1)
    report = classification_report(y_test, y_pred, target_names=['FALSE POSITIVE', 'CONFIRMED'])
    print("--- Relatório Final de Classificação ---")
    print(report)

if __name__ == "__main__":
    main()
