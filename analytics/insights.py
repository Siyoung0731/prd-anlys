"""
이상 탐지와 추세 예측. 둘 다 (라인, 일자)별 일일 불량률 시계열을 기준으로 합니다.

anomalies : 라인별로 "평소와 많이 다른 날"을 찾는다.
            zscore  - 중앙값/MAD 기반 robust z-score (극단값에 덜 흔들림)
            iforest - IsolationForest로 (불량률, 생산량) 조합이 드문 날을 찾음
forecast  : 최근 추세를 직선으로 맞춰 향후 N일의 불량률과 오차 범위를 예측
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

MIN_DAYS = 7  # 라인당 최소 일수 (이보다 적으면 건너뜀)
FORECAST_WINDOW = 60  # 추세 계산에 쓰는 최근 일수
METHODS = ("zscore", "iforest")


class InsightError(Exception):
    pass


def daily_rates(df: pd.DataFrame, line=None) -> pd.DataFrame:
    """(line, date)별 합계로 일일 불량률 계산. 생산량 0인 날은 제외."""
    if df.empty:
        return pd.DataFrame(columns=["line", "date", "produced_qty", "defect_qty", "rate"])
    if line:
        df = df[df["line"] == line]
    g = df.groupby(["line", "date"], as_index=False)[["produced_qty", "defect_qty"]].sum()
    g = g[g["produced_qty"] > 0].copy()
    g["rate"] = g["defect_qty"] / g["produced_qty"]
    return g.sort_values(["line", "date"]).reset_index(drop=True)


def _zscore(rates: pd.Series, threshold: float):
    med = rates.median()
    mad = (rates - med).abs().median()
    if mad > 0:
        z = 0.6745 * (rates - med) / mad
    else:  # 중앙값 편차가 전부 0이면 표준편차로 대체
        std = rates.std(ddof=0)
        z = (rates - med) / std if std > 0 else pd.Series(0.0, index=rates.index)
    return z, med, z.abs() >= threshold


def _iforest(grp: pd.DataFrame, contamination: float):
    X = grp[["rate", "produced_qty"]].to_numpy(dtype=float)
    X = (X - X.mean(axis=0)) / np.where(X.std(axis=0) > 0, X.std(axis=0), 1.0)
    model = IsolationForest(contamination=contamination, random_state=42).fit(X)
    score = -model.score_samples(X)  # 클수록 이상
    return pd.Series(score, index=grp.index), model.predict(X) == -1


def anomalies(df: pd.DataFrame, line=None, method="zscore", threshold=3.0) -> dict:
    if method not in METHODS:
        raise InsightError(f"method는 {list(METHODS)} 중 하나여야 합니다.")
    rates = daily_rates(df, line)
    found, skipped = [], []
    for ln, grp in rates.groupby("line"):
        if len(grp) < MIN_DAYS:
            skipped.append(ln)
            continue
        if method == "zscore":
            score, center, flag = _zscore(grp["rate"], threshold)
        else:
            score, flag = _iforest(grp, contamination=0.05)
            center = grp["rate"].median()
        for i in grp.index[np.asarray(flag)]:
            r = grp.loc[i]
            found.append(
                {
                    "line": ln,
                    "date": r["date"].strftime("%Y-%m-%d"),
                    "defect_rate": round(float(r["rate"]), 6),
                    "expected_rate": round(float(center), 6),
                    "score": round(float(score[i]), 3),
                    "direction": "high" if r["rate"] > center else "low",
                }
            )
    found.sort(key=lambda a: (-abs(a["score"]), a["line"], a["date"]))
    return {
        "method": method,
        "threshold": threshold if method == "zscore" else None,
        "days_analyzed": int(len(rates)),
        "skipped_lines": skipped,
        "anomalies": found,
    }


def forecast(df: pd.DataFrame, line=None, days=7) -> dict:
    rates = daily_rates(df, line)
    out, skipped = [], []
    for ln, grp in rates.groupby("line"):
        grp = grp.tail(FORECAST_WINDOW)
        if len(grp) < MIN_DAYS:
            skipped.append(ln)
            continue
        last = grp["date"].max()
        x = (grp["date"] - grp["date"].min()).dt.days.to_numpy(dtype=float)
        y = grp["rate"].to_numpy(dtype=float)
        slope, intercept = np.polyfit(x, y, 1)
        resid = y - (slope * x + intercept)
        sigma = float(resid.std(ddof=2)) if len(y) > 2 else 0.0
        future = [last + pd.Timedelta(days=d) for d in range(1, days + 1)]
        fx = np.array([(d - grp["date"].min()).days for d in future], dtype=float)
        pred = np.clip(slope * fx + intercept, 0, None)
        change = slope * days
        if abs(change) < max(0.5 * sigma, 1e-9):  # 변화가 잡음 수준이면 '유지'
            trend = "flat"
        else:
            trend = "up" if change > 0 else "down"
        out.append(
            {
                "line": ln,
                "trend": trend,
                "slope_per_day": round(float(slope), 6),
                "recent_rate": round(float(y[-7:].mean()), 6),
                "history": [
                    {"date": d.strftime("%Y-%m-%d"), "defect_rate": round(float(v), 6)}
                    for d, v in zip(grp["date"].tail(30), y[-30:], strict=True)
                ],
                "forecast": [
                    {
                        "date": d.strftime("%Y-%m-%d"),
                        "defect_rate": round(float(p), 6),
                        "lower": round(float(max(p - 1.96 * sigma, 0)), 6),
                        "upper": round(float(p + 1.96 * sigma), 6),
                    }
                    for d, p in zip(future, pred, strict=True)
                ],
            }
        )
    return {"days": days, "skipped_lines": skipped, "lines": out}
