# Exercício 4 — Matriz de Confusão e Curva ROC

## Objetivo

Treinar a **Regressão Logística** com divisão treino/teste (75/25, estratificada) e
analisar os erros em profundidade: matriz de confusão, relatório de classificação,
curva ROC e efeito da mudança de limiar de decisão.

---

## Conceitos-Chave

### Matriz de Confusão

Para um problema binário (fresh = negativo, rotten = positivo):

|  | Predito fresh | Predito rotten |
|---|---|---|
| **Real fresh** | TN | FP |
| **Real rotten** | FN | TP |

- **FP (Falso Positivo):** fruta boa rejeitada → desperdício.
- **FN (Falso Negativo):** fruta podre liberada → risco para o consumidor.

Em inspeção industrial, **FN é mais crítico** que FP.

### Métricas derivadas

$$\text{Precisão} = \frac{TP}{TP+FP}$$

$$\text{Recall} = \frac{TP}{TP+FN}$$

$$\text{F1} = 2 \cdot \frac{\text{Precisão} \cdot \text{Recall}}{\text{Precisão} + \text{Recall}}$$

### Curva ROC e AUC

A ROC plota **TPR (Recall)** vs **FPR (1 - Especificidade)** para todos os limiares possíveis.

- AUC = 0,5 → classificador aleatório.
- AUC = 1,0 → classificador perfeito.
- AUC independe do limiar de decisão.

### Efeito do Limiar

O limiar padrão é 0,5. Mudá-lo afeta o trade-off precisão/recall:

| Limiar ↑ | Efeito |
|---|---|
| Mais alto (ex.: 0,7) | Menos FP, mais FN → maior precisão, menor recall |
| Mais baixo (ex.: 0,3) | Menos FN, mais FP → menor precisão, maior recall |

### Curva Precision-Recall

Mais informativa que ROC em datasets **desbalanceados**: plota precisão vs recall
diretamente, sem depender dos TN (que inflam a especificidade).

---

## Fluxo do Exercício

```
X, y → train_test_split(75/25, stratify)
         ↓
   Pipeline(StandardScaler + LogReg).fit(X_treino, y_treino)
         ↓
   y_pred = predict(X_teste)
   y_prob = predict_proba(X_teste)[:, 1]
         ↓
   classification_report | ConfusionMatrixDisplay | RocCurveDisplay
```

---

## Perguntas e Respostas

### a) Onde estão os erros?

Observe a matriz de confusão: compare FP e FN. Em geral, maçãs podres têm sinais
mais distintos (manchas), então FN (rotten → fresh) tende a ser menor que FP.
Mas depende do dataset.

### b) Limiar 0,7 — o que aumenta?

Elevar para 0,7 exige mais confiança para classificar como "rotten":
- **Precisão** aumenta (menos FP — menos alarmes falsos).
- **Recall** diminui (mais FN — mais frutas podres liberadas).

Útil quando o custo de rejeitar frutas boas é alto.

### c) Coeficientes e intuição

`frac_brown` (fração de pixels marrons) deve ter **coeficiente positivo** na classe *rotten*:
quanto maior a mancha, mais provável ser podre. `V_mean` (brilho médio) deve ser negativo:
frutas boas têm brilho mais uniforme e alto.

### d) Precision-Recall vs ROC

A curva PR é diretamente interpretável: mostra exatamente o que acontece com a qualidade
das previsões positivas conforme você muda o limiar. Prefira-a quando a classe positiva
é rara ou o custo assimétrico importa.

---

## Código Central

```python
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25,
                                            stratify=y, random_state=42)
lr.fit(X_tr, y_tr)

y_pred = lr.predict(X_te)
y_prob = lr.predict_proba(X_te)[:, 1]

print(classification_report(y_te, y_pred))
print("AUC:", roc_auc_score(y_te == "rotten", y_prob))

# Efeito do limiar
y_pred_07 = lr.classes_[(y_prob >= 0.7).astype(int)]
```

---

## Referências

- scikit-learn: [`classification_report`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html), [`RocCurveDisplay`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.RocCurveDisplay.html)
- Hastie et al. — *The Elements of Statistical Learning*, cap. 7.
