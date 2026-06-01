# Exercício 1 — Ranking de Features (Filter)

## Objetivo

Descobrir quais das **11 features clássicas** extraídas das maçãs (cor, forma, textura)
melhor separam as classes *fresh* e *rotten*, usando dois métodos de *filter selection*:
ANOVA (`f_classif`) e Informação Mútua (`mutual_info_classif`).

---

## Conceitos-Chave

### Filter Selection

Métodos *filter* avaliam cada feature **individualmente**, sem treinar um classificador.
São rápidos e servem como triagem inicial.

| Método | Fundamento | Captura relação... |
|---|---|---|
| **ANOVA / f_classif** | Testa se as médias por classe diferem significativamente (estatística F) | Linear |
| **Mutual Information** | Mede quanto a feature reduz a incerteza sobre a classe (entropia) | Linear e não-linear |

### Estatística F (ANOVA)

$$F = \frac{\text{variância entre classes}}{\text{variância dentro das classes}}$$

- **F alto** → classes bem separadas pela feature.
- **p-valor** → probabilidade de observar F tão alto por acaso. Se `p > 0,05`, a feature provavelmente não carrega sinal.

### Informação Mútua (MI)

$$MI(X; Y) = \sum_{x,y} p(x,y) \log \frac{p(x,y)}{p(x)p(y)}$$

- Captura dependências **não-lineares** que o teste F não vê.
- MI = 0 → feature e classe são independentes.

---

## Fluxo do Exercício

```
Imagens (fresh/rotten)
    ↓  segmentar_maca + features_maca
X (160×11), y (160,)
    ↓  f_classif(X, y)       → F, p-valor por feature
    ↓  mutual_info_classif(X, y) → MI por feature
Ranking combinado → comparação dos top-5
```

---

## Perguntas e Respostas

### a) 3 features com maior F — família?

As três primeiras no ranking costumam ser de **cor** (`frac_brown`, `V_std`) e **textura**
(`contraste`, `lbp_var`). Isso faz sentido: maçãs podres têm manchas marrons e textura
irregular — exatamente o que esses descritores medem.

### b) Features com p > 0,05

Podem ser descartadas sem perda significativa. Em geral são features de **forma**
(`eccentricity`, `circularidade`) — a forma da maçã muda pouco entre fresh e rotten,
logo têm baixo poder discriminativo.

### c) Top-5 ANOVA vs Top-5 MI

A **diferença simétrica** (`set_f ^ set_mi`) lista features que aparecem em apenas um dos
rankings. Uma feature que só aparece no top-5 de MI tem relação **não-linear** com a classe:
o teste F não a viu, mas a MI detectou.

### d) Desafio — remover S_mean e rever o ranking

Se `S_mean` domina o ranking e sua remoção altera bastante as posições das demais,
há **multicolinearidade**: outras features de cor estão correlacionadas com `S_mean` e
"pegavam carona" no sinal dela.

---

## Código Central

```python
from sklearn.feature_selection import f_classif, mutual_info_classif, SelectKBest

F, p = f_classif(X, y)
mi   = mutual_info_classif(X, y, random_state=0)

# Ranking ordenado por F
ranking = pd.DataFrame({"feature": nomes, "F": F, "p": p, "MI": mi})
ranking = ranking.sort_values("F", ascending=False)

# Diferença entre os dois métodos
top5_f  = set(nomes[SelectKBest(f_classif,            k=5).fit(X,y).get_support()])
top5_mi = set(nomes[SelectKBest(mutual_info_classif,  k=5).fit(X,y).get_support()])
print(top5_f ^ top5_mi)   # features que só aparecem em um dos rankings
```

---

## Referências

- Guyon & Elisseeff (2003) — *An Introduction to Variable and Feature Selection*, JMLR.
- scikit-learn: [`SelectKBest`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.SelectKBest.html)
