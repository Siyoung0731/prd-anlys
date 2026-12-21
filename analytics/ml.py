"""
로지스틱 회귀로 "이 조건이면 불량일 확률"을 예측합니다.
흐름은 train -> 파일 저장 -> predict
OneHotEncoder : 문자열 범주(라인, 요일, 월)를 0/1 벡터로 변환
StandardScaler : 생산량의 크기를 맞춤
LogisticRegression(class_weight='balanced') : 불량 여부를 0/1로 예측
전처리와 모델을 Pipeline으로 묶어 joblib로 저장합니다.
"""

from datetime import UTC, datetime

import joblib
import pandas as pd
from django.conf import settings
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MIN_ROWS = 10
MODEL_FILE = "defect_model.joblib"


class ModelError(Exception):
    pass


def _model_path():
    return settings.MODEL_DIR / MODEL_FILE


def _features(line, produced_qty, date) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "line": [str(line)],
            "produced_qty": [float(produced_qty)],
            "weekday": [str(date.weekday())],
            "month": [str(date.month)],
        }
    )


def _build_pipeline():
    pre = ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                ["line", "weekday", "month"],
            ),
            ("num", StandardScaler(), ["produced_qty"]),
        ]
    )
    return Pipeline(
        [
            ("pre", pre),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
        ]
    )


def train(df: pd.DataFrame, dataset_id: int, threshold: float) -> dict:
    df = df[df["produced_qty"] > 0]
    if len(df) < MIN_ROWS:
        raise ModelError(
            f"학습에는 생산량이 0보다 큰 행이 최소 {MIN_ROWS}개 필요합니다 (현재 {len(df)}개)."
        )
    """
        원본 CSV에는 "불량 여부"라는 정답 열이 없습니다. 그래서 불량률이 기존
        (threshold, 기본 3%) 이상이면 1, 아니면 0으로 직접 생성.
    """
    y = ((df["defect_qty"] / df["produced_qty"]) >= threshold).astype(int).to_numpy()
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == len(y):
        raise ModelError(
            f"불량률 {threshold:.2%} 기준으로 모든 행이 같은 클래스입니다. threshold를 조정하세요."
        )
    # 특성(입력) 만들기
    X = pd.DataFrame(
        {
            "line": df["line"].astype(str).to_numpy(),
            "produced_qty": df["produced_qty"].astype(float).to_numpy(),
            "weekday": df["date"].dt.weekday.astype(str).to_numpy(),
            "month": df["date"].dt.month.astype(str).to_numpy(),
        }
    )

    metrics = {}
    # Hold-out evaluation only if both classes have enough samples to stratify.
    if min(n_pos, len(y) - n_pos) >= 5 and len(y) >= 30:
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=42
        )
        # 파이프라인
        ev = _build_pipeline().fit(Xtr, ytr)
        metrics = {
            "accuracy": round(float(accuracy_score(yte, ev.predict(Xte))), 4),
            "roc_auc": round(float(roc_auc_score(yte, ev.predict_proba(Xte)[:, 1])), 4),
            "test_rows": len(yte),
        }

    pipe = _build_pipeline().fit(X, y)  # final model uses all data
    info = {
        "dataset_id": dataset_id,
        "threshold": threshold,
        "rows": len(y),
        "defect_class_ratio": round(n_pos / len(y), 4),
        "lines": sorted(X["line"].unique().tolist()),
        "metrics": metrics,
        "trained_at": datetime.now(UTC).isoformat(),
    }
    settings.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    # 학습된 모델과 메타 정보를 파일 하나에 저장. 서버가 재시작해도 모델이 남음
    joblib.dump({"pipeline": pipe, "info": info}, _model_path())
    return info


def _load():
    path = _model_path()
    if not path.exists():
        raise ModelError(
            "학습된 모델이 없습니다. 먼저 POST /api/model/train/ 을 호출하세요."
        )
    return joblib.load(path)  # file is written only by train() above


def model_info():
    return _load()["info"]


def predict(line: str, produced_qty: int, date) -> dict:
    bundle = _load()
    info = bundle["info"]
    if line not in info["lines"]:
        raise ModelError(
            f"학습 데이터에 없는 라인입니다: {line!r} (가능: {info['lines']})"
        )
    X = _features(line, produced_qty, date)
    prob = float(bundle["pipeline"].predict_proba(X)[0, 1])
    return {
        "defect_probability": round(prob, 4),
        "predicted_defect": prob >= 0.5,
        "threshold": info["threshold"],
        "note": f"'불량'은 불량률 ≥ {info['threshold']:.2%} 인 경우를 의미합니다.",
    }
