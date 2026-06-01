# Exercício 5 — Transfer Learning com MobileNetV2

## Objetivo

Usar a **MobileNetV2** pré-treinada no ImageNet como extratora de features.
Cada imagem produz um vetor de **1.280 dimensões** (saída do Global Average Pooling
após os blocos convolucionais). Um classificador clássico é treinado sobre essas features
e comparado com as 11 features manuais dos exercícios anteriores.

---

## Conceitos-Chave

### Transfer Learning

Redes neurais convolucionais treinadas em grandes datasets (como ImageNet, com 1,2M imagens
e 1.000 classes) aprendem representações hierárquicas poderosas:

- **Camadas iniciais**: detectam bordas, texturas, cores.
- **Camadas intermediárias**: detectam partes (olhos, rodas, pétalas).
- **Camadas finais**: representações semânticas de alto nível.

Em **transfer learning modo feature extractor**, a CNN é usada *congelada* (sem atualizar
pesos) apenas para transformar imagens em vetores ricos. Um classificador clássico
(ex.: Regressão Logística) é treinado sobre esses vetores.

### MobileNetV2

- Arquitetura eficiente para dispositivos móveis.
- **~3,5M parâmetros** (vs 25M da ResNet50).
- Com `include_top=False, pooling="avg"`: produz vetor de **1.280 dim** por imagem.
- Pré-processamento específico: `preprocess_input` normaliza pixels para [-1, 1].

### Por que 1.280 features funcionam com ~160 amostras?

A `LogisticRegression` do scikit-learn usa **regularização L2** por padrão (`C=1.0`).
Isso penaliza coeficientes grandes, evitando overfitting mesmo quando o número de features
supera o número de amostras — situação chamada de *p > n*.

### Global Average Pooling (GAP)

Em vez de achatar o mapa de features em um vetor gigante (o que seria sensível à posição),
o GAP calcula a média espacial de cada canal. Isso torna a representação invariante a
pequenas translações e reduz a dimensão para `(n_canais,)` = 1.280.

---

## Fluxo do Exercício

```
Imagem (224×224×3)
    ↓  preprocess_input
    ↓  MobileNetV2(include_top=False, pooling="avg")
   vetor 1280-dim
    ↓  (repetir para todas as 160 imagens)
X_cnn (160×1280)
    ↓  Pipeline(StandardScaler + LogisticRegression)
    ↓  cross_val_score(5-fold)
  acurácia TL
```

---

## Perguntas e Respostas

### a) MobileNetV2 vs features clássicas — diferença em pp

O transfer learning costuma ganhar **5–15 pp** porque as features da CNN capturam
padrões visuais complexos aprendidos em 1,2M imagens. Features manuais são interpretáveis
mas limitadas ao que o engenheiro consegue codificar.

### b) Por que funciona com 1.280 features e ~160 amostras?

A regularização L2 distribui o "peso" de predição entre muitas features, em vez de
concentrar em poucas. Com C=1.0, o modelo não consegue memorizar os dados de treino.

### c) PCA 2D — classes ficam separadas?

As features da CNN tendem a separar melhor porque operam em espaço de representação
muito mais rico (1.280 dim → 2 PCA). As features clássicas (11 dim) podem mostrar
mais sobreposição.

### d) ResNet50 vale o tamanho extra?

Para um problema binário simples, o ganho é marginal. ResNet50 brilha em:
- Datasets grandes com muitas classes.
- Quando a precisão importa mais que a velocidade de inferência.

---

## Código Central

```python
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing import image as keras_image

modelo = MobileNetV2(weights="imagenet", include_top=False, pooling="avg")

def extrair(caminho):
    img = keras_image.load_img(caminho, target_size=(224, 224))
    arr = keras_image.img_to_array(img)
    arr = preprocess_input(arr[None, ...])
    return modelo.predict(arr, verbose=0)[0]

X_cnn = np.array([extrair(p) for p in caminhos])
```

---

## Referências

- Pan & Yang (2010) — *A Survey on Transfer Learning*, IEEE TKDE.
- Yosinski et al. (2014) — *How transferable are features in deep neural networks?*, NeurIPS.
- TensorFlow/Keras: [Transfer learning guide](https://www.tensorflow.org/tutorials/images/transfer_learning)
