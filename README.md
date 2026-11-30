# Deteção de Fadiga Ocular (PERCLOS): Visão Clássica vs. Redes Neuronais

Projeto comparativo de dois sistemas de deteção de fadiga ocular em tempo real via webcam com cálculo de **PERCLOS** (*Percentage of Eyelid Closure*), calibração automática da abertura base e suavização temporal:

1. **Pipeline Clássico (`OpenCV` + `NumPy` + Cascatas Haar):** Deteção facial com cascata Haar, regiões de interesse (*ROIs*) oculares, equalização **CLAHE**, morfologia, contornos, ajuste de elipse (`fitEllipse`), suavização **EMA** e média entre os dois olhos.
2. **Pipeline Neuronal (`MediaPipe` + `MobileNetV2`):** Localização de *landmarks* faciais com **MediaPipe Face Landmarker**, recortes oculares proporcionais (`1.4x`), equalização **CLAHE** no espaço LAB e inferência por regressão contínua (`MAE`) num modelo treinado num dataset híbrido (**WFLW** + **MRL**, incluindo óculos e olhos fechados) com a camada personalizada `SimularReflexoLente`.

## Ficheiros Necessários na Pasta

- Scripts principais em Python (ex.: `webcam_classico_puro.py` e o script da rede neural, `webcam_robusto.py`).
- `modelo_ocular_robusto.keras` (colocar na pasta do projeto ou descarregar via link de partilha/Release).
- `face_landmarker.task` (modelo do MediaPipe Face Landmarker na pasta do projeto).
- As cascatas Haar (`haarcascade_frontalface_default.xml` e `haarcascade_eye.xml`) são procuradas no ambiente e descarregadas automaticamente caso não existam.

## Instalação

```bash
pip install -r requirements.txt