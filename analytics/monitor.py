"""
라인 모니터링: 시뮬레이터(tick) + 상태 판정(snapshot).
실제 설비 연동 시에는 simulate_tick() 대신 설비/PLC가 LineReading을 INSERT 하면 됩니다.
Spring에 빗대면 @Scheduled 로 데이터를 쌓는 Service + 상태를 계산해 주는 Service.
"""

import random
from datetime import timedelta

from django.utils import timezone

from . import ml
from .models import LineReading

LINES = ["A", "B", "C"]
# 라인별 시뮬레이션 특성: (tick당 평균 생산량, 평균 불량률)
PROFILE = {"A": (60, 0.012), "B": (55, 0.045), "C": (50, 0.022)}

WINDOW = 20  # 상태 판정에 쓰는 최근 측정 횟수
SERIES_POINTS = 40  # 화면에 보내는 추이 길이
STALE_SECONDS = 20  # 이 시간 동안 측정이 없으면 '오프라인'
WARN_RATE = 0.03
DANGER_RATE = 0.05
KEEP = timedelta(hours=2)  # 오래된 측정값은 tick 때 정리


def simulate_tick(now=None) -> list[LineReading]:
    """모든 라인에 측정값 1건씩 기록. C라인은 가끔 정지한다."""
    now = now or timezone.now()
    out = []
    for line in LINES:
        base_qty, base_rate = PROFILE[line]
        last = LineReading.objects.filter(line=line).first()
        was_stopped = last is not None and last.produced_qty == 0
        # 정지 상태 전이: 가동 중 3% 확률로 정지, 정지 중 25% 확률로 재가동
        stopped = (
            random.random() > 0.25 if was_stopped else random.random() < 0.03
        )
        if line != "C":
            stopped = False  # 정지 시뮬레이션은 C라인만
        if stopped:
            qty = defects = 0
        else:
            qty = max(1, int(random.gauss(base_qty, base_qty * 0.12)))
            rate = max(0.0, random.gauss(base_rate, base_rate * 0.5))
            if random.random() < 0.04:  # 가끔 불량 급증
                rate *= 3
            defects = min(qty, int(round(qty * rate)))
        out.append(
            LineReading(line=line, recorded_at=now, produced_qty=qty, defect_qty=defects)
        )
    LineReading.objects.bulk_create(out)
    LineReading.objects.filter(recorded_at__lt=now - KEEP).delete()
    return out


def _status(latest, now):
    """가동(running) / 비가동(idle). 정지이거나 측정이 끊기면 비가동."""
    if latest is None or (now - latest.recorded_at).total_seconds() > STALE_SECONDS:
        return "idle"
    return "idle" if latest.produced_qty == 0 else "running"


def _quality(rate):
    """불량률 등급: normal / warning / danger (가동 중일 때만 의미 있음)."""
    if rate >= DANGER_RATE:
        return "danger"
    if rate >= WARN_RATE:
        return "warning"
    return "normal"


def _risk(line, qty, now):
    """학습된 불량 예측 모델이 있으면 현재 조건의 불량 확률을 덧붙인다 (없으면 None)."""
    try:
        return ml.predict(line, max(1, qty), timezone.localdate(now))["defect_probability"]
    except ml.ModelError:
        return None


def snapshot(now=None) -> dict:
    now = now or timezone.now()
    lines = []
    for line in LINES:
        recent = list(LineReading.objects.filter(line=line)[:SERIES_POINTS])[::-1]
        latest = recent[-1] if recent else None
        window = recent[-WINDOW:]
        produced = sum(r.produced_qty for r in window)
        defects = sum(r.defect_qty for r in window)
        rate = defects / produced if produced else 0.0
        status = _status(latest, now)
        quality = _quality(rate) if status == "running" else None
        uptime = sum(1 for r in window if r.produced_qty > 0) / len(window) if window else 0.0
        lines.append(
            {
                "line": line,
                "status": status,
                "quality": quality,
                "window": {
                    "uptime_rate": round(uptime, 4),
                    "produced_qty": produced,
                    "defect_qty": defects,
                    "defect_rate": round(rate, 6),
                    "readings": len(window),
                },
                "latest": None
                if latest is None
                else {
                    "recorded_at": latest.recorded_at.isoformat(),
                    "produced_qty": latest.produced_qty,
                    "defect_qty": latest.defect_qty,
                },
                "predicted_defect_probability": _risk(
                    line, latest.produced_qty if latest else 1, now
                )
                if status == "running"
                else None,
                "series": [
                    {
                        "t": r.recorded_at.isoformat(),
                        "produced_qty": r.produced_qty,
                        "defect_qty": r.defect_qty,
                        "defect_rate": round(r.defect_qty / r.produced_qty, 6)
                        if r.produced_qty
                        else 0.0,
                    }
                    for r in recent
                ],
            }
        )
    alerts = [
        {
            "line": l["line"],
            "type": "idle" if l["status"] == "idle" else l["quality"],
            "defect_rate": l["window"]["defect_rate"],
        }
        for l in lines
        if l["status"] == "idle" or l["quality"] in ("danger", "warning")
    ]
    return {
        "server_time": now.isoformat(),
        "thresholds": {"warning": WARN_RATE, "danger": DANGER_RATE},
        "lines": lines,
        "alerts": alerts,
    }
