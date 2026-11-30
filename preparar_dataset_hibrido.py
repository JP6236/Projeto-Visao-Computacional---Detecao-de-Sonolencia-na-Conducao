import os
import sys
import cv2
import random
import numpy as np
import pandas as pd

IMG_SIZE = 96
MAX_MRL_OCULOS = 2500  # Quantidade equilibrada para não enviesar o modelo


def resolver_pasta_mae_datasets():
    """Encontra a pasta mãe 'Datasets' (ou 'datasets') na raiz do projeto."""
    for nome in ("Datasets", "datasets"):
        if os.path.isdir(nome):
            return nome
    return None


def resolver_wflw_csv(pasta_mae):
    """Localiza labels_wflw.csv dentro da pasta mãe de datasets."""
    candidatos = [
        os.path.join(pasta_mae, "dataset_olhos_wflw"),
        os.path.join(pasta_mae, "WFLW"),
        pasta_mae,
        "dataset_olhos_wflw",
    ]
    for pasta in candidatos:
        csv_path = os.path.join(pasta, "labels_wflw.csv")
        if os.path.isfile(csv_path):
            return pasta, csv_path
    return None, None


def resolver_caminho_mrl(pasta_mae):
    """Localiza mrlEyes_2018_01 dentro da pasta mãe de datasets."""
    candidatos = [
        os.path.join(pasta_mae, "mrlEyes_2018_01"),
        "mrlEyes_2018_01",
    ]
    for raiz in candidatos:
        if os.path.isdir(raiz):
            return raiz
    return None


def aplicar_clahe(img_bgr):
    """Equaliza o contraste local para neutralizar reflexos de óculos e baixa luz."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def main():
    pasta_mae = resolver_pasta_mae_datasets()
    if pasta_mae is None:
        print("[ERRO]: Não foi encontrada a pasta 'Datasets' na raiz do projeto.")
        print("Extrai o .zip do Google Drive para que a pasta 'Datasets' fique na raiz do repositório.")
        sys.exit(1)

    wflw_dir, wflw_csv = resolver_wflw_csv(pasta_mae)
    mrl_path = resolver_caminho_mrl(pasta_mae)
    output_dir = os.path.join(pasta_mae, "dataset_hibrido_final")

    if wflw_csv is None or not os.path.isfile(wflw_csv):
        print(f"[ERRO]: Não foi encontrado 'labels_wflw.csv' dentro de '{pasta_mae}'.")
        print("Verifica a estrutura da pasta 'Datasets' ou corre primeiro a extração do WFLW.")
        sys.exit(1)

    if mrl_path is None:
        print(f"[ERRO]: Não foi encontrada a pasta 'mrlEyes_2018_01' dentro de '{pasta_mae}'.")
        print("Confirma se a pasta do dataset MRL está dentro de 'Datasets'.")
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)
    registos_finais = []

    # 1. Importar e normalizar contraste das imagens do WFLW
    print(f"A processar dataset WFLW a partir de '{wflw_csv}'...")
    df_wflw = pd.read_csv(wflw_csv)
    total_wflw = 0

    for idx, row in df_wflw.iterrows():
        src_path = os.path.join(wflw_dir, str(row["ficheiro"]))
        if not os.path.isfile(src_path):
            continue
        img = cv2.imread(src_path)
        if img is not None:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img_clahe = aplicar_clahe(img)

            nome_novo = f"wflw_{idx}.jpg"
            cv2.imwrite(os.path.join(output_dir, nome_novo), img_clahe)
            registos_finais.append({
                "ficheiro": nome_novo,
                "abertura": row["abertura"],
                "origem": "WFLW",
            })
            total_wflw += 1

    print(f"WFLW importado: {total_wflw} imagens.")

    # 2. Procurar olhos FECHADOS COM ÓCULOS no dataset MRL
    print(f"A procurar olhos fechados com óculos em '{mrl_path}'...")
    candidatos_mrl = []

    for root, _, files in os.walk(mrl_path):
        for file in files:
            if file.endswith(".png") and not file.startswith("."):
                partes = file.split("_")
                if len(partes) >= 5:
                    try:
                        tem_oculos = int(partes[3])   # 1 = Com óculos
                        estado_olho = int(partes[4])  # 0 = Fechado

                        if tem_oculos == 1 and estado_olho == 0:
                            candidatos_mrl.append(os.path.join(root, file))
                    except ValueError:
                        continue

    print(f"Encontradas {len(candidatos_mrl)} imagens de olhos fechados com óculos no MRL.")

    random.seed(42)
    qtd_amostra = min(MAX_MRL_OCULOS, len(candidatos_mrl))
    selecionados_mrl = random.sample(candidatos_mrl, qtd_amostra) if qtd_amostra > 0 else []

    for idx, img_path in enumerate(selecionados_mrl):
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is not None:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img_clahe = aplicar_clahe(img)

            nome_novo = f"mrl_oculos_{idx}.jpg"
            cv2.imwrite(os.path.join(output_dir, nome_novo), img_clahe)
            registos_finais.append({
                "ficheiro": nome_novo,
                "abertura": 0.08,  # Alvo contínuo correspondente a olho fechado natural
                "origem": "MRL_OCULOS",
            })

    if not registos_finais:
        print("[ERRO]: Nenhuma imagem foi adicionada ao dataset híbrido. Verifica os ficheiros dentro de 'Datasets'.")
        sys.exit(1)

    df_final = pd.DataFrame(registos_finais)
    csv_final = os.path.join(output_dir, "labels_hibrido.csv")
    df_final.to_csv(csv_final, index=False)

    print("\n--- Resumo do Dataset Híbrido ---")
    print(df_final["origem"].value_counts())
    print(f"Total final: {len(df_final)} imagens guardadas em '{output_dir}'.")


if __name__ == "__main__":
    main()