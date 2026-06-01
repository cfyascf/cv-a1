# Lista Cafe - Resolucao Comentada

Este documento explica, de forma clara e objetiva, a resolucao dos 11 exercicios do PDF Lista_Cafe_Pipeline_Aula9.pdf.

## Objetivo do projeto

Construir um classificador binario para distinguir graos de cafe de torra:
- dark (mais escura)
- medium (marrom-chocolate)

A pipeline completa segue 5 blocos:
1. Segmentacao do grao
2. Extracao de descritores
3. Selecao de features
4. Treinamento e avaliacao de modelos
5. Analise de erros para melhoria continua

## Exercicio 1 - Visualizacao inicial

Foi gerado um grid 2x6 com amostras aleatorias das duas classes.

Conceito principal:
- Antes de modelar, e essencial inspecionar visualmente os dados para identificar pistas discriminativas (cor, brilho, textura) e possiveis problemas (ruido, iluminacao, imagens inconsistentes).

Artefato gerado:
- amostras.png

## Exercicio 2 - Segmentacao do grao

Foi implementada a funcao segmentar_grao(caminho) retornando (bgr, gray, mask) com esta sequencia:
1. Leitura BGR
2. Conversao para cinza
3. Otsu com THRESH_BINARY_INV
4. Abertura morfologica
5. Fechamento morfologico
6. Maior componente conexa

Conceitos principais:
- Otsu: escolhe automaticamente um limiar separando classes de intensidade.
- THRESH_BINARY_INV: necessario porque o grao e escuro e o fundo e claro.
- Abertura: remove pequenos ruidos isolados.
- Fechamento: preenche buracos na mascara do objeto.
- Maior componente: elimina fragmentos espurios e preserva o grao principal.

Artefato gerado:
- segmentacao_demo.png

## Exercicio 3 - Controle de qualidade da segmentacao

A segmentacao foi aplicada em todas as 300 imagens.
Uma mascara e marcada como falha quando:
- area < 500 pixels, ou
- area > 90% da imagem

Conceito principal:
- QA de pre-processamento: se a segmentacao falha, todas as features ficam contaminadas.

Artefato gerado:
- pasta falhas/ com original e mascara lado a lado para cada falha.

## Exercicio 4 - Extracao de features

Foi implementada a funcao features_grao(caminho) com 11 descritores:

Cor (HSV):
- H_mean, S_mean, V_mean, frac_dark

Forma:
- area, circularidade, solidity, eccentricity

Textura:
- contraste (GLCM), homogeneidade (GLCM), lbp_var

Conceitos principais:
- Cor em HSV ajuda a separar informacao de brilho (V) e saturacao (S).
- Regionprops resume geometria do objeto segmentado.
- GLCM mede coocorrencia de tons de cinza (estrutura de textura).
- LBP captura padroes locais de microtextura.
- Estatisticas de cor/textura devem ser calculadas no objeto mascarado (nao no fundo).

## Exercicio 5 - Tabela de dados

Foi montado um DataFrame com:
- 11 features
- classe
- caminho da imagem

Conceito principal:
- Organizar o dataset tabular permite aplicar analise estatistica, selecao de features e algoritmos de ML de forma padronizada.

Artefato gerado:
- features.csv

## Exercicio 6 - Analise exploratoria

Foram feitos:
- boxplots por classe das 4 features mais promissoras
- teste de Mann-Whitney por feature
- ranking das 5 menores p-values

Conceitos principais:
- Boxplot mostra separacao entre distribuicoes (mediana, dispersao, outliers).
- Mann-Whitney e nao parametrico, apropriado para comparar duas classes sem assumir normalidade.
- Menor p-value indica maior evidencia de diferenca entre classes naquela feature.

Artefato gerado:
- ex06_boxplots.png

## Exercicio 7 - Selecao de features

Foram aplicados tres metodos:
- Filter: SelectKBest (f_classif, k=5)
- Wrapper: RFECV com SVM linear
- Embedded: SelectFromModel com RandomForest (threshold=median)

Conceitos principais:
- Filter avalia cada feature de forma independente.
- Wrapper testa subconjuntos considerando desempenho do modelo.
- Embedded seleciona durante o treinamento do proprio modelo.
- Consenso entre os tres metodos tende a indicar features robustas.

## Exercicio 8 - Quatro classificadores

Modelos treinados com validacao cruzada estratificada (5 folds):
- KNN
- Regressao Logistica
- SVM RBF
- Random Forest

Metricas reportadas:
- acc_mean, acc_std
- f1_mean, f1_std

Conceitos principais:
- Pipeline evita vazamento de dados quando ha padronizacao (StandardScaler).
- StratifiedKFold preserva proporcao de classes em cada fold.
- F1 macro equilibra desempenho entre classes.

## Exercicio 9 - Matriz de confusao e ROC

Para o modelo vencedor:
- train_test_split 80/20 com stratify
- matriz de confusao
- curva ROC e AUC
- classification_report

Conceitos principais:
- Matriz de confusao mostra tipos de erro (falso positivo/falso negativo).
- ROC mostra trade-off entre sensibilidade e taxa de falso alarme.
- AUC resume desempenho discriminativo global.

Artefato gerado:
- ex09_matriz_roc.png

## Exercicio 10 - Analise de erros

Foram listadas ate 5 imagens mal classificadas com:
- classe real
- classe prevista
- probabilidade da classe prevista
- hipotese para causa do erro

Conceitos principais:
- Erros proximos da fronteira de decisao costumam ocorrer em casos de transicao de torra.
- Analise de erro e etapa chave para iterar em segmentacao, features e estrategia de treino.

Artefato gerado:
- ex10_erros.png (quando houver erros)

## Exercicio 11 - Recomendacao para producao

Foi gerado texto objetivo recomendando o melhor modelo com base em:
- acuracia e F1
- interpretabilidade
- latencia de inferencia
- custo de retreino

Conceito principal:
- Escolha de modelo em producao nao depende apenas de metrica; envolve operacao e manutencao.

## Arquivos entregues

- Lista_Cafe_resolucao.ipynb: resolucao completa dos 11 exercicios
- Lista_Cafe_resolucao.md: explicacao didatica da resolucao

## Como executar

No diretorio do projeto:
1. Ative o ambiente virtual
2. Abra o notebook Lista_Cafe_resolucao.ipynb
3. Execute as celulas em ordem

Observacao:
- O notebook detecta automaticamente se deve usar . ou cafe como BASE_DIR.
- As saidas pedidas no enunciado sao salvas no mesmo diretorio base da execucao.
