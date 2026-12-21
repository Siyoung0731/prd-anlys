"""
로지스틱 회귀로 "이 조건이면 불량일 확률"을 예측합니다.
흐름은 train -> 파일 저장 -> predict
OneHotEncoder : 문자열 범주(라인, 요일, 월)를 0/1 벡터로 변환
StandardScaler : 생산량의 크기를 맞춤
LogisticRegression(class_weight='balanced') : 불량 여부를 0/1로 예측
전처리와 모델을 Pipeline으로 묶어 joblib로 저장합니다.
"""

import json
from datetime import UTC, datetime

import joblib
import pandas as pd
from django.conf import settings
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MIN_ROWS = 10
MODEL_FILE = "defect_model.joblib"
HISTORY_FILE = "model_history.json"
HISTORY_LIMIT = 50
FEATURE_LABELS = {
    "line": "라인",
    "produced_qty": "생산량",
    "weekday": "요일",
    "month": "월",
}
MODEL_TYPES = {
    "logistic": "로지스틱 회귀",
    "random_forest": "랜덤 포레스트",
    "gradient_boosting": "그래디언트 부스팅",
}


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


def _classifier(model_type):
    if model_type == "logistic":
        return LogisticRegression(class_weight="balanced", max_iter=1000)
    if model_type == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
        )
    if model_type == "gradient_boosting":
        return GradientBoostingClassifier(random_state=42)
    raise ModelError(f"지원하지 않는 모델입니다: {model_type!r} (가능: {list(MODEL_TYPES)})")


def _build_pipeline(model_type="logistic"):
    pre = ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                ["line", "weekday", "month"],
            ),
            ("num", StandardScaler(), ["produced_qty"]),
        ],
        sparse_threshold=0,  # 트리 계열 모델도 쓰도록 항상 dense 출력
    )
    return Pipeline([("pre", pre), ("clf", _classifier(model_type))])


def _prepare(df: pd.DataFrame, threshold: float):
    """학습/비교 공통 전처리: (X, y)를 만든다."""
    df = df[df["produced_qty"] > 0]
    if len(df) < MIN_ROWS:
        raise ModelError(
            f"학습에는 생산량이 0보다 큰 행이 최소 {MIN_ROWS}개 필요합니다 (현재 {len(df)}개)."
        )
    # 원본 CSV에는 "불량 여부"라는 정답 열이 없어서, 불량률이 threshold 이상이면 1로 직접 생성.
    y = ((df["defect_qty"] / df["produced_qty"]) >= threshold).astype(int).to_numpy()
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == len(y):
        raise ModelError(
            f"불량률 {threshold:.2%} 기준으로 모든 행이 같은 클래스입니다. threshold를 조정하세요."
        )
    X = pd.DataFrame(
        {
            "line": df["line"].astype(str).to_numpy(),
            "produced_qty": df["produced_qty"].astype(float).to_numpy(),
            "weekday": df["date"].dt.weekday.astype(str).to_numpy(),
            "month": df["date"].dt.month.astype(str).to_numpy(),
        }
    )
    return X, y


def _importance(pipe, X, y) -> list[dict]:
    """원본 특성(라인/생산량/요일/월) 단위의 permutation importance (ROC-AUC 하락폭)."""
    res = permutation_importance(
        pipe, X, y, scoring="roc_auc", n_repeats=5, random_state=42
    )
    items = [
        {
            "feature": col,
            "label": FEATURE_LABELS[col],
            "importance": round(float(m), 4),
        }
        for col, m in zip(X.columns, res.importances_mean, strict=True)
    ]
    return sorted(items, key=lambda i: i["importance"], reverse=True)


def train(
    df: pd.DataFrame,
    dataset_id: int,
    threshold: float,
    model_type: str = "logistic",
) -> dict:
    _classifier(model_type)  # 모델 종류 검증
    X, y = _prepare(df, threshold)
    n_pos = int(y.sum())

    metrics = {}
    # 두 클래스 모두 표본이 충분할 때만 hold-out 평가
    if min(n_pos, len(y) - n_pos) >= 5 and len(y) >= 30:
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=42
        )
        ev = _build_pipeline(model_type).fit(Xtr, ytr)
        metrics = {
            "accuracy": round(float(accuracy_score(yte, ev.predict(Xte))), 4),
            "roc_auc": round(float(roc_auc_score(yte, ev.predict_proba(Xte)[:, 1])), 4),
            "test_rows": len(yte),
        }

    pipe = _build_pipeline(model_type).fit(X, y)  # 최종 모델은 전체 데이터로 학습
    info = {
        "version": _next_version(),
        "model_type": model_type,
        "model_label": MODEL_TYPES[model_type],
        "dataset_id": dataset_id,
        "threshold": threshold,
        "rows": len(y),
        "defect_class_ratio": round(n_pos / len(y), 4),
        "lines": sorted(X["line"].unique().tolist()),
        "metrics": metrics,
        "feature_importance": _importance(pipe, X, y),
        "trained_at": datetime.now(UTC).isoformat(),
    }
    settings.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    # 학습된 모델과 메타 정보를 파일 하나에 저장. 서버가 재시작해도 모델이 남음
    joblib.dump({"pipeline": pipe, "info": info}, _model_path())
    _append_history(info)
    return info


def compare(df: pd.DataFrame, threshold: float) -> dict:
    """세 모델을 같은 데이터에서 층화 교차검증으로 비교한다 (저장은 하지 않음)."""
    X, y = _prepare(df, threshold)
    n_pos = int(y.sum())
    folds = min(5, n_pos, len(y) - n_pos)
    if folds < 2:
        raise ModelError(
            "교차검증에는 불량/정상 클래스가 각각 최소 2개 이상 필요합니다."
        )
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    results = []
    for key, label in MODEL_TYPES.items():
        scores = cross_validate(
            _build_pipeline(key), X, y, cv=cv, scoring=["roc_auc", "accuracy"]
        )
        results.append(
            {
                "model_type": key,
                "model_label": label,
                "roc_auc": round(float(scores["test_roc_auc"].mean()), 4),
                "roc_auc_std": round(float(scores["test_roc_auc"].std()), 4),
                "accuracy": round(float(scores["test_accuracy"].mean()), 4),
            }
        )
    results.sort(key=lambda r: r["roc_auc"], reverse=True)
    return {
        "threshold": threshold,
        "rows": len(y),
        "cv_folds": folds,
        "best": results[0]["model_type"],
        "results": results,
    }


def _history_path():
    return settings.MODEL_DIR / HISTORY_FILE


def history() -> list[dict]:
    """학습 이력(최신순)."""
    path = _history_path()
    if not path.exists():
        return []
    return list(reversed(json.loads(path.read_text(encoding="utf-8"))))


def _next_version() -> int:
    items = history()
    return (items[0]["version"] + 1) if items else 1


def _append_history(info: dict) -> None:
    path = _history_path()
    items = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    items.append(info)
    path.write_text(
        json.dumps(items[-HISTORY_LIMIT:], ensure_ascii=False, indent=1),
        encoding="utf-8",
    )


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
