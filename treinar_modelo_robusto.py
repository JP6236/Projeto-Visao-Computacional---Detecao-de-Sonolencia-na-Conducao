import os
import sys
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from sklearn.model_selection import train_test_split

MODEL_OUT = "modelo_ocular_robusto.keras"
IMG_SIZE = 96


@tf.keras.utils.register_keras_serializable()
class SimularReflexoLente(layers.Layer):
    """Camada personalizada que simula reflexos de lentes (glare) durante o treino."""

    def __init__(self, probabilidade=0.35, **kwargs):
        super().__init__(**kwargs)
        self.probabilidade = probabilidade

    def call(self, images, training=None):
        if not training:
            return images

        batch_size = tf.shape(images)[0]
        aplicar = tf.random.uniform((batch_size, 1, 1, 1)) < self.probabilidade
        ruido_brilho = tf.random.uniform((batch_size, 1, 1, 1), minval=15.0, maxval=45.0)

        imagens_com_reflexo = tf.clip_by_value(images + ruido_brilho, 0.0, 255.0)
        return tf.where(aplicar, imagens_com_reflexo, images)

    def get_config(self):
        config = super().get_config()
        config.update({"probabilidade": self.probabilidade})
        return config


def resolver_dataset_hibrido():
    """Localiza a pasta do dataset híbrido dentro de Datasets/datasets ou na raiz."""
    candidatos = []
    env_dir = os.getenv("HYBRID_DATASET_DIR")
    if env_dir:
        candidatos.append(env_dir)

    candidatos.extend([
        os.path.join("Datasets", "dataset_hibrido_final"),
        os.path.join("datasets", "dataset_hibrido_final"),
        "dataset_hibrido_final",
    ])

    for pasta in candidatos:
        csv_path = os.path.join(pasta, "labels_hibrido.csv")
        if os.path.isdir(pasta) and os.path.isfile(csv_path):
            return pasta, csv_path

    return None, None


def main():
    dataset_dir, csv_path = resolver_dataset_hibrido()
    if dataset_dir is None or csv_path is None:
        print("[ERRO]: Não foi encontrado 'dataset_hibrido_final/labels_hibrido.csv'.")
        print("Procurou-se em 'Datasets/dataset_hibrido_final', 'datasets/dataset_hibrido_final' e 'dataset_hibrido_final'.")
        print("Corre primeiro o script de preparação do dataset híbrido ou confirma a estrutura da pasta 'Datasets'.")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    if df.empty or not {"ficheiro", "abertura", "origem"}.issubset(df.columns):
        print(f"[ERRO]: O ficheiro '{csv_path}' está vazio ou sem as colunas esperadas ('ficheiro', 'abertura', 'origem').")
        sys.exit(1)

    X, y, origens = [], [], []
    print(f"A carregar dataset híbrido a partir de '{dataset_dir}'...")

    for _, row in df.iterrows():
        img_path = os.path.join(dataset_dir, str(row["ficheiro"]))
        if not os.path.isfile(img_path):
            continue
        img = cv2.imread(img_path)
        if img is not None:
            if img.shape[0] != IMG_SIZE or img.shape[1] != IMG_SIZE:
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            X.append(img)
            y.append(float(row["abertura"]))
            origens.append(str(row["origem"]))

    if len(X) < 10:
        print(f"[ERRO]: Foram carregadas apenas {len(X)} imagens válidas em '{dataset_dir}'. Verifica as pastas do dataset.")
        sys.exit(1)

    X = np.array(X, dtype="float32")
    y = np.array(y, dtype="float32")
    origens = np.array(origens)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=origens
    )

    base_model = MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )

    base_model.trainable = True
    for layer in base_model.layers[:-35]:
        layer.trainable = False

    model = models.Sequential([
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomBrightness(0.25),
        layers.RandomContrast(0.25),
        SimularReflexoLente(probabilidade=0.35),
        layers.Rescaling(1.0 / 127.5, offset=-1),
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="mae",
        metrics=["mae"],
    )

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
    )

    print("A treinar modelo robusto...")
    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=50,
        batch_size=32,
        callbacks=[early_stop],
    )

    _, mae = model.evaluate(X_val, y_val, verbose=0)
    print(f"\nErro Médio Absoluto na Validação (MAE): {mae:.4f}")

    model.save(MODEL_OUT)
    print(f"Modelo guardado com sucesso como '{MODEL_OUT}'!")


if __name__ == "__main__":
    main()