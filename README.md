# [M2S03 a S05] Atividade Pratica 1 - Deteccao de Ocupacao Predial (Occupancy Detection)

**Curso:** Carreira Tech - Trilha IA (Machine Learning Preditivo com Python)  
**Aluno:** Helyton Renato Goncalves Ronchi  
**Dataset:** Occupancy Detection (UCI Machine Learning Repository, DOI: https://doi.org/10.24432/C5X01N, Licenca CC BY 4.0)

## 1. Auditoria Inicial, Consistencia Fisica e Limitacoes
- datatraining.txt: 8.143 linhas, 0 nulos, 0 duplicadas, alvo {0: 6414 (78,77%), 1: 1729 (21,23%)} - usado exclusivamente no treino.
- datatest.txt: 2.665 linhas, 0 nulos, 0 duplicadas, alvo {0: 1693, 1: 972} - reservado intacto conforme enunciado.
- datatest2.txt: 9.752 linhas, 0 nulos, 0 duplicadas, alvo {0: 7703, 1: 2049} - reservado intacto conforme enunciado.
- Desbalanceamento: Um baseline majoritario (sempre 0) acerta 78,77% no treino; por isso Recall e F1 da classe 1 sao prioritarios nas proximas etapas.
- Multicolinearidade e dominio: Humidity e HumidityRatio tem correlacao linear de 0.9552 (mitigada por regularizacao L2). Light e a variavel de maior peso (luz esquecida acesa pode gerar falso positivo). Coleta restrita a poucos dias em um unico ambiente.

## 2. Decisoes Tecnicas e Validacao Temporal Interna
- Entradas (X): Temperature, Humidity, Light, CO2, HumidityRatio (exclusivamente sensores fisicos; date e indice removidos).
- Variavel-alvo (y): Occupancy (0 = desocupado, 1 = ocupado).
- Pipeline Scikit-Learn: SimpleImputer(strategy=median) -> StandardScaler() -> LogisticRegression(random_state=42, max_iter=1000), ajustado somente em datatraining.txt.
- Validacao temporal interna: Aplicado TimeSeriesSplit(n_splits=4) estritamente dentro de datatraining.txt no notebook (evitando vazamento entre minutos adjacentes), mantendo datatest.txt e datatest2.txt reservados intactos conforme regra da Atividade 1.
- Serializacao e Integridade: artifacts/pipeline_ocupacao_v1.joblib | SHA-256: a5ddd7deca8766f6a2ce51c16da51dbb07e9a8ac0cdfc56ec9d10f51f687c7b0 | Diferenca maxima ao recarregar: 0.0.

## 3. Exemplos de Predicoes (Modelo Recarregado - Percentis Reais do Treino)
| Cenario | Temp | Light | CO2 | Previsto | Prob. Ocupado |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Sala vazia noturna (P10 do treino) | 19.39 | 0.0 | 432.8 | Desocupado (0) | 0.003 |
| Ambiente em repouso diurno (P40 do treino) | 20.22 | 0.0 | 446.0 | Desocupado (0) | 0.0009 |
| Caso limitrofe de transicao (P78 do treino) | 21.5 | 396.0 | 725.5 | Ocupado (1) | 0.6891 |
| Sala ocupada / reuniao ativa (P95 do treino) | 22.39 | 480.67 | 1293.67 | Ocupado (1) | 0.9896 |
