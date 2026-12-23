# [M2S03 a S05] Atividade Pratica 1 - Occupancy Detection (UCI)

**Curso:** Carreira Tech - Trilha IA (Machine Learning Preditivo com Python)  
**Aluno:** Helyton Renato Goncalves Ronchi  
**Dataset:** Occupancy Detection (UCI, CC BY 4.0 - https://doi.org/10.24432/C5X01N)

## 1. Auditoria dos Arquivos
- datatraining.txt: 8143 linhas, 0 nulos, alvo {0: 6414, 1: 1729} (usado no treino)
- datatest.txt: 2665 linhas, 0 nulos, alvo {0: 1693, 1: 972} (reservado intacto conforme enunciado)
- datatest2.txt: 9752 linhas, 0 nulos, alvo {0: 7703, 1: 2049} (reservado intacto conforme enunciado)

## 2. Decisoes Tecnicas (Anti-Vazamento)
- Entradas (X): Temperature, Humidity, Light, CO2, HumidityRatio.
- Alvo (y): Occupancy (0 = desocupado, 1 = ocupado).
- Descartadas: date e indice original para evitar vazamento temporal.
- Pipeline: SimpleImputer(median) + StandardScaler + LogisticRegression(random_state=42, max_iter=1000), ajustado SOMENTE em datatraining.txt.
- Nota metodologica: Conforme orientacao da Atividade 1, datatest.txt e datatest2.txt permanecem reservados sem avaliacao aprofundada nesta etapa.
- Artefato serializado: artifacts/pipeline_ocupacao_v1.joblib (SHA-256: a5ddd7deca8766f6a2ce51c16da51dbb07e9a8ac0cdfc56ec9d10f51f687c7b0, diff recarregamento: 0.0).

## 3. Exemplos de Predicoes (Modelo Recarregado)
| Cenario | Temp | Light | CO2 | Previsto | Prob. Ocupado |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Sala vazia noturna (luz apagada, CO2 baixo) | 20.5 | 0.0 | 430.0 | Desocupado (0) | 0.0006 |
| Inicio de expediente (luz natural moderada) | 21.8 | 210.0 | 580.0 | Desocupado (0) | 0.0143 |
| Caso limitrofe (luz 430 lux, CO2 750 ppm) | 23.2 | 430.0 | 750.0 | Desocupado (0) | 0.3384 |
| Reuniao cheia (CO2 alto, luz artificial) | 24.0 | 480.0 | 1150.0 | Ocupado (1) | 0.8146 |

*(No caso limitrofe com CO2=750 ppm, a probabilidade estimada foi 33,84%, permanecendo abaixo do corte padrao 0.50 do predict().)*
