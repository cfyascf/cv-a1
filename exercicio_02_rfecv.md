# Exercício 2 — RFECV: Escolha Automática de k

## Objetivo

Usar **RFECV** (*Recursive Feature Elimination with Cross-Validation*) para determinar
automaticamente quantas features manter, deixando a validação cruzada decidir o `k` ótimo.

---

## Conceitos-Chave

### RFE — Eliminação Recursiva de Features

O RFE é um método *wrapper*: usa um classificador como árbitro para avaliar subconjuntos
de features.

**Algoritmo:**
1. Treina o classificador com todas as `n` features.
2. Ranqueia as features pela importância do modelo (coeficientes para SVM/LogReg,
   `feature_importances_` para RF).
3. Remove a(s) feature(s) de menor importância.
4. Repete até atingir o número mínimo desejado.

### RFECV — RFE com Validação Cruzada

Executa o RFE para cada possível `k` e usa **validação cruzada** para medir a acurácia
de cada subconjunto. Escolhe o `k` que maximiza a acurácia média.

```
k=11 → CV → acurácia
k=10 → CV → acurácia
...
k=1  → CV → acurácia
         ↓
     k* = argmax(acurácia)
```

### Por que normalizar antes?

O SVM linear mede importância pelos **coeficientes** do hiperplano de separação.
Features em escalas diferentes produzem coeficientes incomparáveis — o `StandardScaler`
garante que todas competem em igualdade.

### Custo computacional

Para 11 features e 5-fold CV: até **11 × 5 = 55 ajustes** de SVM.
Em datasets grandes (milhares de features), prefira *filter* primeiro e *wrapper* só
nas sobreviventes.

---

## Fluxo do Exercício

```
X (normalizado) → RFECV(SVM linear, cv=5)
    └→ curva acurácia vs k
    └→ k* e conjunto de features mantidas
```

---

## Perguntas e Respostas

### a) Quantas features o RFECV escolheu? A curva é monotônica?

O `k*` é impresso por `rfe.n_features_`. Uma curva com **pico claro** indica que features
extras prejudicam (ruído). Uma curva **plana** depois do pico indica que mais features
não ajudam, mas também não atrapalham.

### b) Coincidência com o top-5 do Exercício 1?

Alta coincidência confirma que as features mais discriminativas são estáveis ao método de
seleção. Divergências revelam features com efeito não-linear que o ANOVA do Ex.1 não viu.

### c) LogReg vs SVM — as features mudam?

Ambos são modelos lineares, mas com regularizadores diferentes (`L2` em ambos por padrão).
Pequenas diferenças são esperadas. Grandes diferenças indicam que a fronteira entre as
classes não é puramente linear.

### d) Random Forest prefere k maior?

Sim, geralmente. Árvores de decisão são menos prejudicadas por features redundantes porque
o critério de split (Gini/Entropy) sempre escolhe a feature mais informativa disponível.
Assim, o RF "consome" features úteis sem custo extra.

---

## Código Central

```python
from sklearn.feature_selection import RFECV
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold

X_norm = StandardScaler().fit_transform(X)

rfe = RFECV(
    estimator=SVC(kernel="linear", C=1.0),
    step=1,
    cv=StratifiedKFold(5, shuffle=True, random_state=0),
    scoring="accuracy",
    min_features_to_select=1,
)
rfe.fit(X_norm, y)

print(f"k ótimo: {rfe.n_features_}")
print("Mantidas:", [n for n, m in zip(nomes, rfe.support_) if m])
```

---

## Referências

- scikit-learn: [`RFECV`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.RFECV.html)
- Guyon & Elisseeff (2003) — *An Introduction to Variable and Feature Selection*, JMLR.
