from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

FEATURES = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]
ALVO = "Occupancy"
COLUNAS_DESCARTADAS = ["date"]


def sha256_arquivo(caminho: Path) -> str:
    h = hashlib.sha256()
    with caminho.open("rb") as f:
        for bloco in iter(lambda: f.read(65536), b""):
            h.update(bloco)
    return h.hexdigest()


def auditar_datasets() -> dict:
    resumo = {}
    for nome in ["datatraining.txt", "datatest.txt", "datatest2.txt"]:
        df = pd.read_csv(DATA_DIR / nome)
        resumo[nome] = {
            "linhas": int(df.shape[0]),
            "colunas": list(df.columns),
            "nulos_total": int(df.isnull().sum().sum()),
            "duplicadas": int(df.duplicated().sum()),
            "distribuicao_alvo": {int(k): int(v) for k, v in df[ALVO].value_counts().items()},
        }
    return resumo


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== 1. AUDITORIA DOS ARQUIVOS UCI (OCCUPANCY DETECTION) ===")
    auditoria = auditar_datasets()
    for nome, info in auditoria.items():
        print(f"- {nome}: {info["linhas"]} linhas | nulos={info["nulos_total"]} | alvo={info["distribuicao_alvo"]}")

    # Carrega SOMENTE datatraining.txt para ajuste do pipeline (zero vazamento)
    df_treino = pd.read_csv(DATA_DIR / "datatraining.txt")
    X_treino = df_treino[FEATURES].copy()
    y_treino = df_treino[ALVO].astype(int).copy()

    assert "date" not in X_treino.columns, "Erro: coluna date nao pode entrar em X!"
    assert list(X_treino.columns) == FEATURES

    print("\n=== 2. CONSTRUCAO E TREINAMENTO DO PIPELINE (APENAS TREINO) ===")
    pipeline = Pipeline(
        steps=[
            ("imputador", SimpleImputer(strategy="median")),
            ("escalonador", StandardScaler()),
            ("classificador", LogisticRegression(random_state=42, max_iter=1000)),
        ]
    )
    pipeline.fit(X_treino, y_treino)
    print("Pipeline treinado com sucesso:", [step[0] for step in pipeline.steps])

    # Cenarios de exemplo para demonstracao de inferencia
    exemplos = pd.DataFrame(
        [
            {"cenario": "Sala vazia noturna (luz apagada, CO2 baixo)", "Temperature": 20.5, "Humidity": 25.0, "Light": 0.0, "CO2": 430.0, "HumidityRatio": 0.00375},
            {"cenario": "Inicio de expediente (luz natural moderada)", "Temperature": 21.8, "Humidity": 27.5, "Light": 210.0, "CO2": 580.0, "HumidityRatio": 0.00448},
            {"cenario": "Caso limitrofe (luz 430 lux, CO2 750 ppm)", "Temperature": 23.2, "Humidity": 27.3, "Light": 430.0, "CO2": 750.0, "HumidityRatio": 0.00480},
            {"cenario": "Reuniao cheia (CO2 alto, luz artificial)", "Temperature": 24.0, "Humidity": 31.0, "Light": 480.0, "CO2": 1150.0, "HumidityRatio": 0.00575},
        ]
    )

    X_exemplos = exemplos[FEATURES]
    probs_orig = pipeline.predict_proba(X_exemplos)[:, 1]
    preds_orig = pipeline.predict(X_exemplos)

    # Serializacao do Pipeline completo
    caminho_modelo = ARTIFACTS_DIR / "pipeline_ocupacao_v1.joblib"
    joblib.dump(pipeline, caminho_modelo)
    hash_modelo = sha256_arquivo(caminho_modelo)

    # Teste de carregamento do artefato salvo e verificacao de equivalencia
    pipeline_carregado = joblib.load(caminho_modelo)
    probs_carr = pipeline_carregado.predict_proba(X_exemplos)[:, 1]
    preds_carr = pipeline_carregado.predict(X_exemplos)

    diff_maxima = float(np.max(np.abs(probs_orig - probs_carr)))
    assert np.array_equal(preds_orig, preds_carr), "Divergencia nas classes previstas!"
    assert diff_maxima == 0.0, f"Divergencia nas probabilidades: {diff_maxima}"

    print("\n=== 3. SERIALIZACAO E VERIFICACAO DE INTEGRIDADE ===")
    print(f"Artefato salvo: {caminho_modelo}")
    print(f"SHA-256:        {hash_modelo}")
    print(f"Diff maxima entre modelo em memoria e carregado: {diff_maxima}")

    tabela_pred = exemplos.copy()
    tabela_pred["classe_prevista"] = preds_carr
    tabela_pred["interpretacao"] = np.where(preds_carr == 1, "Ocupado (1)", "Desocupado (0)")
    tabela_pred["prob_ocupado"] = np.round(probs_carr, 4)

    print("\n=== 4. EXEMPLOS DE PREDICOES (MODELO RECARREGADO) ===")
    print(tabela_pred[["cenario", "Temperature", "Light", "CO2", "interpretacao", "prob_ocupado"]].to_string(index=False))

    relatorio = {
        "auditoria": auditoria,
        "features": FEATURES,
        "alvo": ALVO,
        "modelo_arquivo": caminho_modelo.name,
        "modelo_sha256": hash_modelo,
        "diff_maxima_recarregamento": diff_maxima,
        "exemplos_predicao": tabela_pred.to_dict(orient="records"),
    }
    (ARTIFACTS_DIR / "relatorio_execucao.json").write_text(json.dumps(relatorio, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
