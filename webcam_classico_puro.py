import cv2
import os
import tempfile
import urllib.request
import numpy as np
import time
from collections import deque

_FICHEIROS_TEMP_CASCADE = []


def carregar_cascade_seguro(nome_ficheiro):
    """Carrega um Haar Cascade contornando problemas de acentos no caminho no Windows."""
    pasta_script = os.path.dirname(os.path.abspath(__file__))
    candidatos = [
        os.path.join(pasta_script, nome_ficheiro),
        os.path.join(os.getcwd(), nome_ficheiro),
    ]
    if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
        candidatos.append(os.path.join(cv2.data.haarcascades, nome_ficheiro))

    # Tenta abrir diretamente primeiro
    for caminho in candidatos:
        if caminho and os.path.isfile(caminho) and os.path.getsize(caminho) > 0:
            clf = cv2.CascadeClassifier(caminho)
            if not clf.empty():
                return clf

    # Se falhar por codificação/acentos no C++ do OpenCV, lê via Python e usa caminho temporário
    for caminho in candidatos:
        if caminho and os.path.isfile(caminho) and os.path.getsize(caminho) > 0:
            try:
                with open(caminho, "rb") as f:
                    dados = f.read()
                if b"<opencv_storage>" in dados:
                    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".xml")
                    tmp.write(dados)
                    tmp.close()
                    _FICHEIROS_TEMP_CASCADE.append(tmp.name)
                    clf = cv2.CascadeClassifier(tmp.name)
                    if not clf.empty():
                        return clf
            except Exception:
                pass

    # Último recurso: descarregar do repositório oficial do OpenCV
    url = f"https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/{nome_ficheiro}"
    destino = os.path.join(pasta_script, nome_ficheiro)
    try:
        print(f"[INFO]: A descarregar '{nome_ficheiro}' para '{destino}'...")
        urllib.request.urlretrieve(url, destino)
        if os.path.isfile(destino) and os.path.getsize(destino) > 0:
            with open(destino, "rb") as f:
                dados = f.read()
            if b"<opencv_storage>" in dados:
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".xml")
                tmp.write(dados)
                tmp.close()
                _FICHEIROS_TEMP_CASCADE.append(tmp.name)
                clf = cv2.CascadeClassifier(tmp.name)
                if not clf.empty():
                    return clf
            clf = cv2.CascadeClassifier(destino)
            if not clf.empty():
                return clf
    except Exception as exc:
        print(f"[AVISO]: Falha ao descarregar '{nome_ficheiro}': {exc}")

    return cv2.CascadeClassifier()


# 1. CARREGAR CASCATAS HAAR DO OPENCV
face_cascade = carregar_cascade_seguro("haarcascade_frontalface_default.xml")
eye_cascade = carregar_cascade_seguro("haarcascade_eye.xml")

if face_cascade.empty():
    print("[ERRO CRÍTICO]: Não foi possível carregar 'haarcascade_frontalface_default.xml'.")
    print("Dica: Garante que tens o pacote 'opencv-python' instalado ou coloca o XML na mesma pasta do script.")
    for temp_path in _FICHEIROS_TEMP_CASCADE:
        try:
            if os.path.isfile(temp_path):
                os.remove(temp_path)
        except Exception:
            pass
    exit()

# Fatores relativos à abertura normal calibrada do utilizador
FATOR_SEMICERRADO = 0.70
FATOR_FECHADO = 0.40

# Suavização temporal (EMA)
ALPHA_EMA = 0.25

# Parâmetros de calibragem e PERCLOS
FRAMES_CALIBRACAO = 60
JANELA_PERCLOS = 60
LIMIAR_PERCLOS_ALERTA = 0.45


def aplicar_clahe_cinza(gray_img):
    """Equaliza o contraste local em escala de cinzentos para lidar com sombras/reflexos."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    return clahe.apply(gray_img)


def obter_rois_olhos(gray_frame, face_box):
    """
    Extrai ROIs antropométricas centradas nos olhos a partir da caixa da cara,
    evitando que o cascade puxe o recorte para cima (sobrancelhas).
    """
    x, y, w, h = face_box

    # Faixa vertical centrada na linha dos olhos (evita topo da testa/sobrancelhas e maçãs do rosto)
    roi_y1 = y + int(h * 0.28)
    roi_y2 = y + int(h * 0.46)

    mid_x = x + w // 2
    dir_x1, dir_x2 = x + int(w * 0.12), mid_x - int(w * 0.02)
    esq_x1, esq_x2 = mid_x + int(w * 0.02), x + int(w * 0.88)

    rois = []
    for (x1, x2, nome) in [(dir_x1, dir_x2, "DIR"), (esq_x1, esq_x2, "ESQ")]:
        x1_c = max(0, x1)
        y1_c = max(0, roi_y1)
        x2_c = min(gray_frame.shape[1], x2)
        y2_c = min(gray_frame.shape[0], roi_y2)

        box_final = (x1_c, y1_c, x2_c, y2_c)
        sub = gray_frame[y1_c:y2_c, x1_c:x2_c]
        if sub.size == 0:
            rois.append((None, box_final, nome))
            continue

        # Refinamento moderado apenas se o olho detetado estiver perto do centro vertical da faixa
        if not eye_cascade.empty():
            eyes = eye_cascade.detectMultiScale(
                sub, scaleFactor=1.15, minNeighbors=4, minSize=(18, 12)
            )
            if len(eyes) > 0:
                sub_h, sub_w = sub.shape[:2]
                # Filtra deteções muito em cima ou muito em baixo
                candidatos_olho = [
                    b for b in eyes
                    if (b[1] + b[3] * 0.5) >= sub_h * 0.25 and (b[1] + b[3] * 0.5) <= sub_h * 0.80
                ]
                if candidatos_olho:
                    ex, ey, ew, eh = max(candidatos_olho, key=lambda b: b[2] * b[3])
                    pad_x = int(ew * 0.15)
                    pad_y = int(eh * 0.20)
                    fx1 = max(0, x1_c + ex - pad_x)
                    fy1 = max(roi_y1, y1_c + ey - pad_y)
                    fx2 = min(gray_frame.shape[1], x1_c + ex + ew + pad_x)
                    fy2 = min(roi_y2, y1_c + ey + eh + pad_y)
                    if fx2 > fx1 and fy2 > fy1:
                        box_final = (fx1, fy1, fx2, fy2)

        crop = gray_frame[box_final[1]:box_final[3], box_final[0]:box_final[2]].copy()
        rois.append((crop, box_final, nome))

    return rois


def medir_abertura_contorno_elipse(eye_gray):
    """
    Estima abertura ocular via morfologia + seleção de contorno central/plausível + elipse.
    Retorna (indice_abertura_bruto, imagem_debug_bgr, elipse_ou_none).
    """
    if eye_gray is None or eye_gray.size == 0:
        return 0.0, None, None

    padrao = cv2.resize(eye_gray, (96, 64))
    eq = aplicar_clahe_cinza(padrao)
    blur = cv2.GaussianBlur(eq, (5, 5), 0)

    # C mais baixo (4) ajuda a apanhar a pupila/íris mesmo com pouca luz ou sombra
    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, blockSize=15, C=4
    )

    mask_central = np.zeros_like(thresh)
    mask_central[18:48, 18:78] = 255
    thresh = cv2.bitwise_and(thresh, mask_central)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    limpo = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=1)
    limpo = cv2.morphologyEx(limpo, cv2.MORPH_CLOSE, kernel, iterations=1)

    contornos, _ = cv2.findContours(limpo, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    debug_vis = cv2.cvtColor(eq, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(debug_vis, (18, 18), (78, 48), (100, 100, 100), 1)

    if not contornos:
        return 0.0, debug_vis, None

    cx_alvo, cy_alvo = 48.0, 33.0
    melhor_cnt = None
    melhor_pontuacao = -1.0

    for c in contornos:
        area = cv2.contourArea(c)
        if area < 12.0:
            continue
        m = cv2.moments(c)
        if m["m00"] <= 1e-5:
            continue
        cx = m["m10"] / m["m00"]
        cy = m["m01"] / m["m00"]
        dist = np.hypot(cx - cx_alvo, cy - cy_alvo)
        # Penalização mais forte à distância do centro para evitar cantos/extremidades
        pontuacao = area / (1.0 + dist * 0.35)
        if pontuacao > melhor_pontuacao:
            melhor_pontuacao = pontuacao
            melhor_cnt = c

    if melhor_cnt is None:
        return 0.0, debug_vis, None

    cv2.drawContours(debug_vis, [melhor_cnt], -1, (255, 255, 0), 1)

    if len(melhor_cnt) >= 5:
        ellipse = cv2.fitEllipse(melhor_cnt)
        (_, _), (eixo1, eixo2), _ = ellipse
        eixo_menor = min(eixo1, eixo2)
        eixo_maior = max(eixo1, eixo2)
        if eixo_maior > 1e-5:
            razao = eixo_menor / eixo_maior
            abertura = float(np.clip((razao - 0.15) / 0.50, 0.0, 1.0))
            cv2.ellipse(debug_vis, ellipse, (0, 255, 255), 1)
            return abertura, debug_vis, ellipse

    _, _, bw, bh = cv2.boundingRect(melhor_cnt)
    if bw > 0:
        abertura = float(np.clip((bh / bw) / 0.55, 0.0, 1.0))
        return abertura, debug_vis, None

    return 0.0, debug_vis, None


def classificar_abertura(valor, limiar_fechado, limiar_semicerrado):
    if valor < limiar_fechado:
        return "FECHADO", (0, 0, 255), 1.0
    elif valor < limiar_semicerrado:
        return "SEMICERRADO", (0, 165, 255), 0.7
    else:
        return "ABERTO", (0, 255, 0), 0.0


cap = cv2.VideoCapture(0)
time.sleep(0.5)

if not cap.isOpened():
    print("[ERRO CRÍTICO]: Não foi possível aceder à webcam.")
    for temp_path in _FICHEIROS_TEMP_CASCADE:
        try:
            if os.path.isfile(temp_path):
                os.remove(temp_path)
        except Exception:
            pass
    exit()

nome_janela = "Visao Classica (Haar + Contornos/Elipse)"
cv2.namedWindow(nome_janela, cv2.WINDOW_NORMAL)
cv2.resizeWindow(nome_janela, 800, 560)

historico_sonolencia = deque(maxlen=JANELA_PERCLOS)
amostras_calibracao = []
abertura_base = 0.65
ema_dir = None
ema_esq = None

print("\n[INFO]: Modo clássico iniciado. Mantém os olhos abertos na calibração inicial.")
print("Teclas: 'c' para recalibrar | 'q' para sair.")

try:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            continue

        h_orig, w_orig = frame.shape[:2]
        largura_alvo = 640
        if w_orig > largura_alvo:
            escala = largura_alvo / w_orig
            frame = cv2.resize(frame, (largura_alvo, int(h_orig * escala)))

        h, w, _ = frame.shape
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_eq = aplicar_clahe_cinza(gray)

        faces = face_cascade.detectMultiScale(
            gray_eq, scaleFactor=1.12, minNeighbors=5, minSize=(90, 90)
        )

        limiar_fechado = abertura_base * FATOR_FECHADO
        limiar_semicerrado = abertura_base * FATOR_SEMICERRADO

        peso_frame = 0.0
        leituras_frame = []
        paineis_olhos = []
        face_detetada = len(faces) > 0

        if face_detetada:
            face_box = max(faces, key=lambda b: b[2] * b[3])
            fx, fy, fw, fh = face_box
            cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (255, 180, 0), 2)

            rois_olhos = obter_rois_olhos(gray, face_box)

            valores_olhos = []

            for idx_lado, (crop_olho, box_olho, nome_lado) in enumerate(rois_olhos):
                abertura_raw, vis_olho, _ = medir_abertura_contorno_elipse(crop_olho)

                if abertura_raw > 0.0 or crop_olho is not None:
                    if idx_lado == 0:
                        ema_dir = abertura_raw if ema_dir is None else (ALPHA_EMA * abertura_raw + (1 - ALPHA_EMA) * ema_dir)
                        valor_suave = ema_dir
                    else:
                        ema_esq = abertura_raw if ema_esq is None else (ALPHA_EMA * abertura_raw + (1 - ALPHA_EMA) * ema_esq)
                        valor_suave = ema_esq

                    valores_olhos.append(valor_suave)
                    leituras_frame.append(valor_suave)
                    estado_olho, cor_olho, _ = classificar_abertura(valor_suave, limiar_fechado, limiar_semicerrado)

                    cv2.rectangle(frame, (box_olho[0], box_olho[1]), (box_olho[2], box_olho[3]), cor_olho, 2)

                    if vis_olho is not None:
                        painel = cv2.resize(vis_olho, (150, 110))
                        cv2.putText(painel, f"{nome_lado}: {estado_olho} ({valor_suave:.2f})", (5, 16),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, cor_olho, 1)
                        paineis_olhos.append(painel)

            # Média entre os dois olhos para o estado global e peso do frame
            if len(valores_olhos) > 0:
                abertura_media = float(np.mean(valores_olhos))
                _, _, peso_frame = classificar_abertura(abertura_media, limiar_fechado, limiar_semicerrado)

            if len(amostras_calibracao) < FRAMES_CALIBRACAO and len(leituras_frame) > 0:
                amostras_calibracao.append(float(np.mean(leituras_frame)))
                abertura_base = float(np.percentile(amostras_calibracao, 75))
                progresso = int((len(amostras_calibracao) / FRAMES_CALIBRACAO) * 100)
                cv2.putText(frame, f"A CALIBRAR: {progresso}%", (10, h - 42),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        else:
            cv2.putText(frame, "ROSTO NAO DETETADO", (10, 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

        if len(paineis_olhos) == 2:
            hud_olhos = cv2.hconcat(paineis_olhos)
            hh, hw, _ = hud_olhos.shape
            if hh <= h and hw <= w:
                frame[0:hh, 0:hw] = hud_olhos
            else:
                hud_ajustado = cv2.resize(hud_olhos, (min(hw, w), min(hh, h)))
                frame[0:hud_ajustado.shape[0], 0:hud_ajustado.shape[1]] = hud_ajustado

        if face_detetada and len(amostras_calibracao) >= FRAMES_CALIBRACAO:
            historico_sonolencia.append(peso_frame)

        perclos = (sum(historico_sonolencia) / len(historico_sonolencia)) if len(historico_sonolencia) > 0 else 0.0

        cv2.putText(
            frame,
            f"PERCLOS: {perclos*100:.1f}% | Base: {abertura_base:.2f} | Semi<{limiar_semicerrado:.2f} Fech<{limiar_fechado:.2f}",
            (10, h - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 0),
            2
        )

        if perclos >= LIMIAR_PERCLOS_ALERTA and len(historico_sonolencia) > 45:
            cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 255), 8)
            cv2.putText(frame, "ALERTA: FADIGA DETETADA!", (w // 2 - 150, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow(nome_janela, frame)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord('q'):
            break
        elif tecla == ord('c'):
            amostras_calibracao.clear()
            historico_sonolencia.clear()
            ema_dir = None
            ema_esq = None
            print("\n[INFO]: A recalibrar...")
finally:
    cap.release()
    cv2.destroyAllWindows()
    for temp_path in _FICHEIROS_TEMP_CASCADE:
        try:
            if os.path.isfile(temp_path):
                os.remove(temp_path)
        except Exception:
            pass