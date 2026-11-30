<<<<<<< HEAD
# Deteção de Fadiga Ocular (PERCLOS)
### Visão Clássica vs. Redes Neuronais

Projeto de deteção de fadiga ocular em tempo real através de webcam, utilizando duas abordagens distintas: visão computacional clássica e redes neuronais.

## 1. Estrutura do Projeto

```text
projeto/
├── Datasets/
│   ├── WFLW/
│   │   ├── WFLW_images/
│   │   └── WFLW_annotations/
│   ├── mrlEyes_2018_01/
│   ├── dataset_olhos_wflw/
│   └── dataset_hibrido_final/
│
├── webcam_classico_puro.py
├── webcam_robusto.py
├── WFLW_Correction_EAR.py
├── preparar_dataset_hibrido.py
├── treinar_modelo_robusto.py
├── modelo_ocular_robusto.keras
├── face_landmarker.task
├── requirements.txt
└── README.md
```

## 2. Datasets e Ficheiros Necessários

Os datasets não estão incluídos no repositório GitHub devido à sua dimensão. Devem ser descarregados através do link do Google Drive do projeto.

Após o descarregamento, manter a pasta `Datasets` na raiz do projeto, respeitando a estrutura apresentada.

O dataset `dataset_hibrido_final` já se encontra disponível no Google Drive, pronto a utilizar no treino do modelo.

Os ficheiros `modelo_ocular_robusto.keras` e `face_landmarker.task` também são necessários para executar o sistema neuronal.

## 3. Instalação

Clonar o repositório:

```bash
git clone <URL_DO_REPOSITORIO>
cd <NOME_DO_PROJETO>
```

Instalar as dependências:

```bash
pip install -r requirements.txt
```

## 4. Execução

Ambos os sistemas utilizam a webcam e realizam uma calibração inicial da abertura normal dos olhos.

**Visão Clássica:**

```bash
python webcam_classico_puro.py
```

**Rede Neuronal:**

```bash
python webcam_robusto.py
```

## 5. Controlos

Durante a execução, estão disponíveis os seguintes controlos:

| Tecla | Funcionalidade |
|:---:|---|
| `C` | Reinicia a calibração da abertura ocular e limpa o histórico PERCLOS. |
| `Q` | Encerra a execução e fecha as janelas. |

### Seleção da webcam

Por defeito, os scripts utilizam a primeira câmara disponível:

```python
cv2.VideoCapture(0)
```

Caso seja necessário utilizar outra câmara, basta alterar o índice (`0`, `1`, `2`, etc.) no respetivo script.

## 6. Preparação dos Datasets e Treino (Opcional)

Caso seja necessário regenerar os datasets ou treinar novamente o modelo, executar os scripts pela seguinte ordem:

**1. Extrair os recortes oculares do WFLW:**

```bash
python WFLW_Correction_EAR.py
```

**2. Gerar o dataset híbrido (WFLW + MRL):**

```bash
python preparar_dataset_hibrido.py
```

**3. Treinar o modelo neuronal:**

```bash
python treinar_modelo_robusto.py
```

O treino é opcional, uma vez que o dataset híbrido final e o modelo treinado já estão disponíveis no Google Drive do projeto.

=======
# Deteção de Fadiga Ocular (PERCLOS)
### Visão Clássica vs. Redes Neuronais

Projeto de deteção de fadiga ocular em tempo real através de webcam, utilizando duas abordagens distintas: visão computacional clássica e redes neuronais.

## 1. Estrutura do Projeto

```text
projeto/
├── Datasets/
│   ├── WFLW/
│   │   ├── WFLW_images/
│   │   └── WFLW_annotations/
│   ├── mrlEyes_2018_01/
│   ├── dataset_olhos_wflw/
│   └── dataset_hibrido_final/
│
├── webcam_classico_puro.py
├── webcam_robusto.py
├── WFLW_Correction_EAR.py
├── preparar_dataset_hibrido.py
├── treinar_modelo_robusto.py
├── modelo_ocular_robusto.keras
├── face_landmarker.task
├── requirements.txt
└── README.md
```

## 2. Datasets e Ficheiros Necessários

Os datasets não estão incluídos no repositório GitHub devido à sua dimensão. Devem ser descarregados através do link do Google Drive do projeto.

Após o descarregamento, manter a pasta `Datasets` na raiz do projeto, respeitando a estrutura apresentada.

O dataset `dataset_hibrido_final` já se encontra disponível no Google Drive, pronto a utilizar no treino do modelo.

Os ficheiros `modelo_ocular_robusto.keras` e `face_landmarker.task` também são necessários para executar o sistema neuronal.

## 3. Instalação

Clonar o repositório:

```bash
git clone <URL_DO_REPOSITORIO>
cd <NOME_DO_PROJETO>
```

Instalar as dependências:

```bash
pip install -r requirements.txt
```

## 4. Execução

Ambos os sistemas utilizam a webcam e realizam uma calibração inicial da abertura normal dos olhos.

**Visão Clássica:**

```bash
python webcam_classico_puro.py
```

**Rede Neuronal:**

```bash
python webcam_robusto.py
```

## 5. Controlos

Durante a execução, estão disponíveis os seguintes controlos:

| Tecla | Funcionalidade |
|:---:|---|
| `C` | Reinicia a calibração da abertura ocular e limpa o histórico PERCLOS. |
| `Q` | Encerra a execução e fecha as janelas. |

### Seleção da webcam

Por defeito, os scripts utilizam a primeira câmara disponível:

```python
cv2.VideoCapture(0)
```

Caso seja necessário utilizar outra câmara, basta alterar o índice (`0`, `1`, `2`, etc.) no respetivo script.

## 6. Preparação dos Datasets e Treino (Opcional)

Caso seja necessário regenerar os datasets ou treinar novamente o modelo, executar os scripts pela seguinte ordem:

**1. Extrair os recortes oculares do WFLW:**

```bash
python WFLW_Correction_EAR.py
```

**2. Gerar o dataset híbrido (WFLW + MRL):**

```bash
python preparar_dataset_hibrido.py
```

**3. Treinar o modelo neuronal:**

```bash
python treinar_modelo_robusto.py
```

O treino é opcional, uma vez que o dataset híbrido final e o modelo treinado já estão disponíveis no Google Drive do projeto.

>>>>>>> f92fcc723bf2aff6fda3b9200975a672369e0dc4
