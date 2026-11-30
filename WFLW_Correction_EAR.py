import os
import sys
import cv2
import numpy as np
import pandas as pd

# Índices dos olhos na anotação de 98 pontos do WFLW
IDX_OLHO_DIR = list(range(60, 68))  # 60 a 67
IDX_OLHO_ESQ = list(range(68, 76))  # 68 a 75


def resolver_pasta_mae_datasets():
    """Encontra a pasta mãe 'Datasets' ou 'datasets' se existir."""
    for nome in ("Datasets", "datasets"):
        if os.path.isdir(nome):
            return nome
    return None


def resolver_caminho_wflw(pasta_mae=None):
    """Localiza a pasta do WFLW dentro da pasta mãe de datasets ou na raiz."""
    candidatos_raiz = []
    if pasta_mae:
        candidatos_raiz.append(os.path.join(pasta_mae, "WFLW"))
        candidatos_raiz.append(pasta_mae)
    candidatos_raiz.extend([
        os.path.join("Datasets", "WFLW"),
        os.path.join("datasets", "WFLW"),
        "WFLW",
        ".",
    ])

    for raiz in candidatos_raiz:
        img_dir = os.path.join(raiz, "WFLW_images")
        annot_file = os.path.join(
            raiz,
            "WFLW_annotations",
            "list_98pt_rect_attr_train_test",
            "list_98pt_rect_attr_train.txt",
        )
        if os.path.isdir(img_dir) and os.path.isfile(annot_file):
            return img_dir, annot_file

    return None, None


def calcular_ear_wflw(pts):
    """
    Calcula o EAR a partir dos 8 pontos do olho no formato WFLW:
    pts[0] = canto esquerdo, pts[4] = canto direito
    pts[1,2,3] = pálpebra superior, pts[7,6,5] = pálpebra inferior
    """
    v1 = np.linalg.norm(pts[1] - pts[7])
    v2 = np.linalg.norm(pts[2] - pts[6])
    v3 = np.linalg.norm(pts[3] - pts[5])
    horiz = np.linalg.norm(pts[0] - pts[4])

    if horiz < 1e-6:
        return 0.0
    return (v1 + v2 + v3) / (3.0 * horiz)


def extrair_recorte(img, pts, img_size=96):
    """Recorta o olho com margem proporcional de 40% da largura do olho."""
    min_x, min_y = np.min(pts, axis=0)
    max_x, max_y = np.max(pts, axis=0)

    largura = max_x - min_x
    altura = max_y - min_y
    if largura < 15 or altura < 5:
        return None

    cx, cy = (min_x + max_x) / 2, (min_y + max_y) / 2
    lado = int(largura * 1.4) // 2

    h_img, w_img, _ = img.shape
    x1, y1 = max(0, int(cx - lado)), max(0, int(cy - lado))
    x2, y2 = min(w_img, int(cx + lado)), min(h_img, int(cy + lado))

    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return cv2.resize(crop, (img_size, img_size))


def main():
    pasta_mae = resolver_pasta_mae_datasets()
    img_dir, annot_file = resolver_caminho_wflw(pasta_mae)

    if os.getenv("WFLW_OUTPUT_DIR"):
        output_dir = os.getenv("WFLW_OUTPUT_DIR")
    elif pasta_mae:
        output_dir = os.path.join(pasta_mae, "dataset_olhos_wflw")
    else:
        output_dir = "dataset_olhos_wflw"

    if img_dir is None or annot_file is None:
        print("[ERRO]: Não foi possível encontrar as pastas/anotações do WFLW.")
        print("Descarrega os datasets do link no README.md e coloca 'Datasets/WFLW' (com 'WFLW_images' e 'WFLW_annotations') na raiz do projeto.")
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)
    registos = []
    print(f"[INFO]: A ler anotações em '{annot_file}'...")
    print(f"[INFO]: A ler imagens em '{img_dir}'...")

    with open(annot_file, "r", encoding="utf-8", errors="ignore") as f:
        linhas = f.readlines()

    for i, linha in enumerate(linhas):
        dados = linha.strip().split()
        if len(dados) < 207:
            continue

        coords = np.array([float(x) for x in dados[:196]]).reshape(98, 2)
        img_rel_path = dados[206]
        img_path = os.path.join(img_dir, img_rel_path)

        img = cv2.imread(img_path)
        if img is None:
            continue

        for lado_nome, indices in [("dir", IDX_OLHO_DIR), ("esq", IDX_OLHO_ESQ)]:
            pts_olho = coords[indices]
            ear = calcular_ear_wflw(pts_olho)

            ear_clamped = np.clip(ear, 0.0, 0.45)
            abertura_norm = ear_clamped / 0.45

            crop = extrair_recorte(img, pts_olho, img_size=96)
            if crop is not None:
                nome_ficheiro = f"olho_{i}_{lado_nome}.jpg"
                cv2.imwrite(os.path.join(output_dir, nome_ficheiro), crop)
                registos.append({
                    "ficheiro": nome_ficheiro,
                    "ear_bruto": round(float(ear), 4),
                    "abertura": round(float(abertura_norm), 4),
                })

    df = pd.DataFrame(registos)
    df.to_csv(os.path.join(output_dir, "labels_wflw.csv"), index=False)
    print(f"Concluído! Extraídos {len(df)} olhos válidos em '{output_dir}'.")


if __name__ == "__main__":
    main()