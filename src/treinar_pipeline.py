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
COLUNAS_ESPERADAS = ["date", "Temperature", "Humidity", "Light", "CO2", "HumidityRatio", "Occupancy"]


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
        assert list(df.columns) == COLUNAS_ESPERADAS
        resumo[nome] = {
            "linhas": int(df.shape[0]),
            "colunas": list(df.columns),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "nulos_total": int(df.isnull().sum().sum()),
            "duplicadas": int(df.duplicated().sum()),
            "distribuicao_alvo": {int(k): int(v) for k, v in df[ALVO].value_counts().items()},
        }
    return resumo


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    auditoria = auditar_datasets()

    df_treino = pd.read_csv(DATA_DIR / "datatraining.txt")
    X_treino = df_treino[FEATURES].copy()
    y_treino = df_treino[ALVO].astype(int).copy()
    assert "date" not in X_treino.columns

    anomalias_fisicas = {
        "light_negativo": int((X_treino["Light"] < 0).sum()),
        "co2_nao_positivo": int((X_treino["CO2"] <= 0).sum()),
        "umidade_fora_0_100": int(((X_treino["Humidity"] < 0) | (X_treino["Humidity"] > 100)).sum()),
    }
    corr_umidade = float(X_treino["Humidity"].corr(X_treino["HumidityRatio"]))
    stats_treino = X_treino.describe().round(4).to_dict()

    pipeline = Pipeline(
        steps=[
            ("imputador", SimpleImputer(strategy="median")),
            ("escalonador", StandardScaler()),
            ("classificador", LogisticRegression(random_state=42, max_iter=1000)),
        ]
    )
    pipeline.fit(X_treino, y_treino)

    q = X_treino.quantile([0.10, 0.40, 0.78, 0.95]).round(5)
    nomes_cenarios = [
        "Sala vazia noturna (P10 do treino)",
        "Ambiente em repouso diurno (P40 do treino)",
        "Caso limitrofe de transicao (P78 do treino)",
        "Sala ocupada / reuniao ativa (P95 do treino)",
    ]
    exemplos = q.reset_index(drop=True)
    exemplos.insert(0, "cenario", nomes_cenarios)

    dentro_faixa = {}
    for col in FEATURES:
        c_min, c_max = float(X_treino[col].min()), float(X_treino[col].max())
        dentro_faixa[col] = bool(((exemplos[col] >= c_min) & (exemplos[col] <= c_max)).all())
    assert all(dentro_faixa.values())

    X_ex = exemplos[FEATURES]
    probs_orig = pipeline.predict_proba(X_ex)[:, 1]
    preds_orig = pipeline.predict(X_ex)

    caminho_modelo = ARTIFACTS_DIR / "pipeline_ocupacao_v1.joblib"
    joblib.dump(pipeline, caminho_modelo)
    hash_modelo = sha256_arquivo(caminho_modelo)

    pipeline_carregado = joblib.load(caminho_modelo)
    probs_carr = pipeline_carregado.predict_proba(X_ex)[:, 1]
    preds_carr = pipeline_carregado.predict(X_ex)

    diff_maxima = float(np.max(np.abs(probs_orig - probs_carr)))
    assert np.array_equal(preds_orig, preds_carr)
    assert diff_maxima == 0.0

    tabela_pred = exemplos.copy()
    tabela_pred["classe_prevista"] = preds_carr
    tabela_pred["interpretacao"] = np.where(preds_carr == 1, "Ocupado (1)", "Desocupado (0)")
    tabela_pred["prob_ocupado"] = np.round(probs_carr, 4)

    relatorio = {
        "auditoria": auditoria,
        "anomalias_fisicas_treino": anomalias_fisicas,
        "correlacao_humidity_humidityratio": round(corr_umidade, 4),
        "estatisticas_treino": stats_treino,
        "exemplos_dentro_faixa_treino": dentro_faixa,
        "features": FEATURES,
        "alvo": ALVO,
        "modelo_arquivo": caminho_modelo.name,
        "modelo_sha256": hash_modelo,
        "diff_maxima_recarregamento": diff_maxima,
        "exemplos_predicao": tabela_pred.to_dict(orient="records"),
    }
    (ARTIFACTS_DIR / "relatorio_execucao.json").write_text(json.dumps(relatorio, indent=2, ensure_ascii=False), encoding="utf-8")
    print("OK SCRIPT | SHA-256:", hash_modelo, "| Corr HumidityRatio:", round(corr_umidade, 4))
    print(tabela_pred[["cenario", "Temperature", "Light", "CO2", "interpretacao", "prob_ocupado"]].to_string(index=False))


if __name__ == "__main__":
    main()
