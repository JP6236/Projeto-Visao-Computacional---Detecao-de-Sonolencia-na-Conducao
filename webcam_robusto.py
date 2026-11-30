import os
import cv2
import numpy as np
import mediapipe as mp
import time
from collections import deque
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.models import load_model
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 1. DEFINIÇÃO DA CAMADA PERSONALIZADA (tem de vir ANTES de load_model)
@tf.keras.utils.register_keras_serializable()
class SimularReflexoLente(layers.Layer):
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

MODELO_PATH = "modelo_ocular_robusto.keras"
LANDMARKER_PATH = "face_landmarker.task"

for ficheiro_obrigatorio in (MODELO_PATH, LANDMARKER_PATH):
    if not os.path.isfile(ficheiro_obrigatorio):
        print(f"\n[ERRO CRÍTICO]: Ficheiro '{ficheiro_obrigatorio}' não encontrado.")
        print("Garante que 'modelo_ocular_robusto.keras' e 'face_landmarker.task' estão na mesma pasta deste script (na raiz do repositório).")
        print("Consulta o README.md caso precises de descarregar ou confirmar a localização destes ficheiros.")
        exit()

# 2. CARREGAR O MODELO PASSANDO O OBJECTO PERSONALIZADO
try:
    modelo_abertura = load_model(
        MODELO_PATH,
        custom_objects={"SimularReflexoLente": SimularReflexoLente},
        compile=False,
    )
    print(f"\n[SUCESSO]: '{MODELO_PATH}' carregado com sucesso!")
except Exception as e:
    print(f"\n[ERRO CRÍTICO]: Não foi possível carregar '{MODELO_PATH}'. Detalhe: {e}")
    exit()

# 1. DEFINIÇÃO DA CAMADA PERSONALIZADA (Necessária para o Keras carregar o modelo)
@tf.keras.utils.register_keras_serializable()
class SimularReflexoLente(layers.Layer):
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

# 2. CARREGAR O MODELO PASSANDO O OBJECTO PERSONALIZADO
try:
    modelo_abertura = load_model(
        'modelo_ocular_robusto.keras', 
        custom_objects={'SimularReflexoLente': SimularReflexoLente}, 
        compile=False
    )
    print("\n[SUCESSO]: 'modelo_ocular_robusto.keras' carregado com sucesso!")
except Exception as e:
    print(f"\n[ERRO CRÍTICO]: Não foi possível carregar o modelo. Detalhe: {e}")
    exit()

IMG_SIZE = 96

# Fatores relativos à abertura normal calibrada do utilizador
FATOR_SEMICERRADO = 0.72  # Abaixo de 72% da base = Semicerrado
FATOR_FECHADO = 0.42      # Abaixo de 42% da base = Fechado

# Índices do MediaPipe para os olhos
OLHO_ESQUERDO = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
OLHO_DIREITO = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]

def aplicar_clahe(img_bgr):
    """Equaliza o contraste local para neutralizar sombras e reflexos de óculos."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

def obter_recorte_proporcional(frame, landmarks, indices_corte, h, w):
    """Recorta o olho com a mesma margem proporcional (1.4x) usada no treino."""
    xs = [landmarks[idx].x * w for idx in indices_corte]
    ys = [landmarks[idx].y * h for idx in indices_corte]
    
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    
    largura = max_x - min_x
    cx, cy = (min_x + max_x) / 2, (min_y + max_y) / 2
    lado = int(largura * 1.4) // 2
    
    x1, y1 = max(0, int(cx - lado)), max(0, int(cy - lado))
    x2, y2 = min(w, int(cx + lado)), min(h, int(cy + lado))
    
    crop = frame[y1:y2, x1:x2].copy()
    return crop, (x1, y1, x2, y2)

def classificar_abertura(valor_abertura, limiar_fechado, limiar_semicerrado):
    if valor_abertura < limiar_fechado:
        return "FECHADO", (0, 0, 255), 1.0
    elif valor_abertura < limiar_semicerrado:
        return "SEMICERRADO", (0, 165, 255), 0.8
    else:
        return "ABERTO", (0, 255, 0), 0.0

# Configuração do MediaPipe Face Landmarker
base_options = python.BaseOptions(
    model_asset_path=LANDMARKER_PATH,
    delegate=python.BaseOptions.Delegate.CPU,
)
options = vision.FaceLandmarkerOptions(base_options=base_options, output_face_blendshapes=False, num_faces=1)

NOME_JANELA = 'Pipeline Robusto: MediaPipe + MobileNetV2 (CLAHE)'
cv2.namedWindow(NOME_JANELA, cv2.WINDOW_AUTOSIZE)

cap = cv2.VideoCapture(1)
time.sleep(0.5)

if not cap.isOpened():
    print("[ERRO CRÍTICO]: Não foi possível aceder à webcam.")
    exit()

historico_sonolencia = deque(maxlen=35)

# Variáveis de calibração automática
amostras_calibracao = []
FRAMES_CALIBRACAO = 60
abertura_base = 0.65  # Valor provisório inicial

print("\n[INFO]: Sistema pronto. Olha normalmente para a câmara durante 3 segundos para calibrar...")
print("Dica: Pressiona a tecla 'c' a qualquer momento para recalibrar (ex: ao colocar óculos).")

with vision.FaceLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            continue
            
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        detection_result = landmarker.detect(mp_image)
        
        altura_alvo, largura_alvo = 150, 150
        janela_olhos_visual = np.zeros((altura_alvo, largura_alvo * 2, 3), dtype=np.uint8)
        
        peso_sonolencia_frame = 0.0
        face_detetada = False

        # Limiares dinâmicos com base na calibração atual
        limiar_fechado_atual = abertura_base * FATOR_FECHADO
        limiar_semicerrado_atual = abertura_base * FATOR_SEMICERRADO

        if detection_result.face_landmarks:
            face_detetada = True
            landmarks = detection_result.face_landmarks[0]
            
            crop_dir, box_dir = obter_recorte_proporcional(frame, landmarks, OLHO_DIREITO, h, w)
            crop_esq, box_esq = obter_recorte_proporcional(frame, landmarks, OLHO_ESQUERDO, h, w)
            
            recortes_prontos = []
            leituras_frame = []

            # Processar Olho Direito
            if crop_dir.size > 0:
                crop_dir_eq = aplicar_clahe(crop_dir)
                img_proc = cv2.resize(crop_dir_eq, (IMG_SIZE, IMG_SIZE)).astype('float32')
                
                pred_dir = modelo_abertura.predict(np.expand_dims(img_proc, axis=0), verbose=0)[0][0]
                leituras_frame.append(pred_dir)
                
                estado_dir, cor_dir, peso_dir = classificar_abertura(pred_dir, limiar_fechado_atual, limiar_semicerrado_atual)
                peso_sonolencia_frame = max(peso_sonolencia_frame, peso_dir)
                
                cv2.rectangle(frame, (box_dir[0], box_dir[1]), (box_dir[2], box_dir[3]), cor_dir, 2)
                crop_dir_res = cv2.resize(crop_dir, (largura_alvo, altura_alvo))
                cv2.putText(crop_dir_res, f"{estado_dir} ({pred_dir:.2f})", (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.42, cor_dir, 2)
                recortes_prontos.append(crop_dir_res)

            # Processar Olho Esquerdo
            if crop_esq.size > 0:
                crop_esq_eq = aplicar_clahe(crop_esq)
                img_proc = cv2.resize(crop_esq_eq, (IMG_SIZE, IMG_SIZE)).astype('float32')
                
                pred_esq = modelo_abertura.predict(np.expand_dims(img_proc, axis=0), verbose=0)[0][0]
                leituras_frame.append(pred_esq)
                
                estado_esq, cor_esq, peso_esq = classificar_abertura(pred_esq, limiar_fechado_atual, limiar_semicerrado_atual)
                peso_sonolencia_frame = max(peso_sonolencia_frame, peso_esq)
                
                cv2.rectangle(frame, (box_esq[0], box_esq[1]), (box_esq[2], box_esq[3]), cor_esq, 2)
                crop_esq_res = cv2.resize(crop_esq, (largura_alvo, altura_alvo))
                cv2.putText(crop_esq_res, f"{estado_esq} ({pred_esq:.2f})", (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.42, cor_esq, 2)
                recortes_prontos.append(crop_esq_res)

            # Executar calibração nos primeiros frames
            if len(amostras_calibracao) < FRAMES_CALIBRACAO and len(leituras_frame) > 0:
                amostras_calibracao.append(np.mean(leituras_frame))
                abertura_base = float(np.percentile(amostras_calibracao, 75))
                progresso = int((len(amostras_calibracao) / FRAMES_CALIBRACAO) * 100)
                cv2.putText(frame, f"A CALIBRAR OLHOS: {progresso}%", (10, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            if len(recortes_prontos) == 2:
                janela_olhos_visual = cv2.hconcat([recortes_prontos[0], recortes_prontos[1]])
                cv2.line(janela_olhos_visual, (largura_alvo, 0), (largura_alvo, altura_alvo), (0, 0, 0), 2)
        else:
            cv2.putText(janela_olhos_visual, "A PROCURAR ROSTO", (20, altura_alvo // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        if face_detetada and len(amostras_calibracao) >= FRAMES_CALIBRACAO:
            historico_sonolencia.append(peso_sonolencia_frame)
            
        perclos = (sum(historico_sonolencia) / len(historico_sonolencia)) if len(historico_sonolencia) > 0 else 0.0
        
        # Embutir miniaturas dos olhos no canto superior esquerdo
        h_v, w_v, _ = janela_olhos_visual.shape
        frame[0:h_v, 0:w_v] = janela_olhos_visual
        
        # Barra de telemetria no fundo
        cv2.putText(frame, f"PERCLOS: {perclos*100:.1f}% | Base: {abertura_base:.2f} (Semi<{limiar_semicerrado_atual:.2f})", 
                    (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 0), 2)
        
        # Alerta visual crítico de fadiga
        if perclos >= 0.75 and len(historico_sonolencia) > 30:
            cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 255), 10)
            cv2.putText(frame, "ALERTA: FADIGA DETETADA!", (w // 2 - 180, h // 2), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow(NOME_JANELA, frame)
        
        key = cv2.waitKey(10) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            amostras_calibracao.clear()
            historico_sonolencia.clear()
            print("\n[INFO]: A recalibrar... Olha normalmente para a câmara.")

cap.release()
cv2.destroyAllWindows()