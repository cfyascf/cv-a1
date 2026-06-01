# Exercício 3 — Comparar 4 Classificadores

## Objetivo

Treinar e comparar **KNN, Regressão Logística, SVM (RBF) e Random Forest** nas mesmas
features, usando **validação cruzada estratificada** (5-fold) como protocolo de avaliação.

---

## Conceitos-Chave

### Os 4 Classificadores

| Classificador | Ideia central | Parâmetros-chave |
|---|---|---|
| **KNN** | Prediz pela classe majoritária dos k vizinhos mais próximos | `k` (n_neighbors), métrica de distância |
| **Regressão Logística** | Fronteira linear → probabilidade via sigmoid | `C` (inverso da regularização L2) |
| **SVM RBF** | Maximiza margem no espaço projetado pelo kernel | `C`, `gamma` |
| **Random Forest** | Ensemble de árvores treinadas em subamostras aleatórias | `n_estimators`, `max_features` |

### Validação Cruzada Estratificada (StratifiedKFold)

Divide os dados em `k` folds mantendo a **proporção de classes** em cada fold.
Essencial para datasets balanceados (80×80) e obrigatória para desbalanceados.

```
[fold1 | fold2 | fold3 | fold4 | fold5]
 teste    treino               treino
```

### Pipeline para evitar vazamento

O `StandardScaler` deve ser fitado **apenas nos dados de treino** de cada fold.
Encapsulá-lo em um `Pipeline` garante isso automaticamente.

### Métricas: Acurácia vs F1

- **Acurácia**: fração de predições corretas. Enganosa em datasets desbalanceados.
- **F1 macro**: média harmônica de precisão e recall, calculada por classe e depois
  agregada. Mais justa quando as classes têm tamanhos diferentes.

---

## Fluxo do Exercício

```
X, y
  ├── Pipeline(StandardScaler + KNN)   → cross_val_score(5-fold)
  ├── Pipeline(StandardScaler + LogReg)→ cross_val_score(5-fold)
  ├── Pipeline(StandardScaler + SVM)   → cross_val_score(5-fold)
  └── RandomForest                     → cross_val_score(5-fold)
         ↓
   Tabela: Classificador | Média | Desvio
```

---

## Perguntas e Respostas

### a) Maior média vs menor desvio

Tipicamente:
- **SVM RBF ou RF** → maior acurácia média (capturam fronteiras não-lineares).
- **RF** → menor desvio (ensemble reduz variância).
- **KNN** → mais sensível ao número de features (maldição da dimensionalidade).

### b) Impacto de usar só 5 features

**KNN** se beneficia mais: sem features irrelevantes, a distância euclidiana é mais
significativa. **RF** muda pouco porque já filtra features internamente.

### c) Ranking muda com F1?

Com o dataset balanceado (80×80), F1 e acurácia concordam. Se houver desbalanceamento,
o classificador que prediz sempre a classe majoritária terá acurácia alta mas F1 baixo.

### d) Melhor n_neighbors no KNN

O GridSearch pode surpreender: em datasets pequenos com boa separação, k=3 já funciona.
Em dados ruidosos, k=11 ou k=15 suaviza a fronteira e evita overfitting.

---

## Código Central

```python
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

clfs = {
    "KNN":     Pipeline([("sc", StandardScaler()),
                          ("clf", KNeighborsClassifier(5, weights="distance"))]),
    "LogReg":  Pipeline([("sc", StandardScaler()),
                          ("clf", LogisticRegression(max_iter=1000))]),
    "SVM RBF": Pipeline([("sc", StandardScaler()),
                          ("clf", SVC(kernel="rbf", probability=True))]),
    "RF":      RandomForestClassifier(n_estimators=300, random_state=0),
}

cv = StratifiedKFold(5, shuffle=True, random_state=42)
for nome, clf in clfs.items():
    s = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
    print(f"{nome:10s}: {s.mean():.4f} ± {s.std():.4f}")
```

---

## Referências

- scikit-learn: [`cross_val_score`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_val_score.html)
- Hastie, Tibshirani & Friedman — *The Elements of Statistical Learning*, caps. 4, 7, 15.
