# Exercício 6 — Pipeline Integrado com GridSearchCV

## Objetivo

Montar um **único `Pipeline`** que encadeia: padronização → seleção de features →
classificação. Usar `GridSearchCV` para encontrar simultaneamente o melhor número de
features (`k`) e a melhor regularização (`C`), **dentro** da validação cruzada.

---

## Conceitos-Chave

### Pipeline do scikit-learn

Um `Pipeline` encadeia transformações e um estimador final. O método `.fit()` executa
todos os passos sequencialmente. O `.predict()` aplica os transformadores salvos e
chama o classificador.

```
StandardScaler → SelectKBest → LogisticRegression
     fit_transform      fit_transform       fit
     transform          transform           predict
```

### Por que Pipeline evita vazamento de informação?

Se você fitar o `SelectKBest` **antes** do CV, ele usa informação do conjunto de teste
para escolher features → acurácia inflada (otimismo artificial).

Dentro de um `Pipeline + cross_val_score`:
1. Em cada fold, o selector é **fitado apenas no treino**.
2. O teste recebe apenas a transformação, **sem influenciar o fit**.

### GridSearchCV

Testa todas as combinações de hiperparâmetros usando CV interna:

```
grade = {"sel__k": [3, 5, 7, 11], "clf__C": [0.1, 1.0, 10.0]}
# 4 × 3 = 12 combinações × 5 folds = 60 treinamentos
```

O prefixo `sel__` e `clf__` referencia os passos nomeados do Pipeline.

### SelectKBest vs PCA

| | SelectKBest | PCA |
|---|---|---|
| **O que faz** | Mantém k features originais | Projeta em k componentes principais |
| **Interpretabilidade** | Alta (features nomeadas) | Baixa (combinações lineares) |
| **Critério** | Discriminativo (F de ANOVA) | Máxima variância (não discriminativo) |
| **Quando preferir** | Features significativas, interpretação importa | Dados com alta correlação entre features |

---

## Fluxo do Exercício

```
X, y
  ↓
Pipeline(StandardScaler → SelectKBest → LogisticRegression)
  ↓
GridSearchCV(grade={k: [3,5,7,11], C: [0.1,1,10]}, cv=5-fold)
  ↓
busca.best_params_ → k*, C*
busca.best_score_  → acurácia 5-fold
```

---

## Perguntas e Respostas

### a) Qual k e C venceram? Faz sentido?

Com ~160 amostras e 11 features, é comum que:
- **k=5 ou k=7** vença (evita overfitting por ruído nas features menos informativas).
- **C=1.0 ou C=0.1** vença (regularização moderada-forte protege contra overfitting).

Se k=11 e C=10 vencerem, o modelo está confiante de que todas as features são úteis
e a fronteira é fácil de separar.

### b) Por que o Pipeline evita vazamento?

O `SelectKBest` recalcula os scores F **usando apenas os dados de treino de cada fold**.
Os dados de teste são transformados com os thresholds do treino, sem influenciar a seleção.
Isso garante uma estimativa de acurácia honesta.

### c) O k muda com SVC RBF?

O kernel RBF transforma o espaço de features e é menos sensível a features redundantes
que modelos lineares. Pode escolher k maior porque a distância no espaço projetado
absorve o ruído de features pouco informativas.

### d) SelectKBest vs PCA — qual vence?

Depende da estrutura dos dados:
- Se as features são **discriminativas e pouco correlacionadas**: SKB tende a ganhar.
- Se as features são **altamente correlacionadas**: PCA condensa o sinal em menos componentes.

Para as 11 features manuais (que foram projetadas para ser informativas), SKB costuma
ganhar ou empatar com PCA, mantendo a vantagem da interpretabilidade.

---

## Código Central

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold

pipe = Pipeline([
    ("sc",  StandardScaler()),
    ("sel", SelectKBest(score_func=f_classif)),
    ("clf", LogisticRegression(max_iter=1000)),
])

grade = {
    "sel__k": [3, 5, 7, 11],
    "clf__C": [0.1, 1.0, 10.0],
}

busca = GridSearchCV(pipe, grade,
                     cv=StratifiedKFold(5, shuffle=True, random_state=42),
                     scoring="accuracy", n_jobs=-1)
busca.fit(X, y)

print("Melhor combinação:", busca.best_params_)
print(f"Acurácia: {busca.best_score_:.4f}")
```

---

## Referências

- scikit-learn: [`Pipeline`](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html), [`GridSearchCV`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html)
- Géron — *Hands-On ML with Scikit-Learn, Keras and TensorFlow*, cap. 2.
