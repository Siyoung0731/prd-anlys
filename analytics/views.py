from django.conf import settings
from django.db import transaction
from django.shortcuts import redirect
from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import APIView

from . import analysis, insights, ml, monitor
from .csv_validation import CSVValidationError, parse_and_validate
from .models import Dataset, ProductionRecord
from .serializers import (
    AnalysisQuerySerializer,
    AnomalyQuerySerializer,
    CompareSerializer,
    DatasetSerializer,
    ForecastQuerySerializer,
    PredictSerializer,
    TrainSerializer,
)


def _resolve_dataset(dataset_id):
    """Explicit id, else the most recent upload. Returns (dataset, error_response)."""
    qs = Dataset.objects.all()
    ds = qs.filter(pk=dataset_id).first() if dataset_id else qs.first()
    if ds is None:
        msg = (
            f"데이터셋 {dataset_id}을(를) 찾을 수 없습니다."
            if dataset_id
            else "업로드된 데이터가 없습니다."
        )
        return None, Response({"error": msg}, status=status.HTTP_404_NOT_FOUND)
    return ds, None


class IndexView(APIView):
    """Lists the available endpoints (GET /api/)."""

    def get(self, request):
        # Browsers (Accept: text/html) get the main page; use ?format=json to force JSON.
        if (
            "text/html" in request.headers.get("Accept", "")
            and "format" not in request.query_params
        ):
            return redirect("home")
        base = request.build_absolute_uri("/api/")
        return Response(
            {
                "uploads": {
                    "url": base + "uploads/",
                    "methods": {
                        "POST": "CSV 업로드 (multipart 'file')",
                        "GET": "업로드 목록",
                    },
                },
                "analysis": {
                    "url": base + "analysis/",
                    "methods": {
                        "GET": "?group_by=line,period&period=day|week|month&line=&start=&end=&dataset="
                    },
                },
                "model_train": {
                    "url": base + "model/train/",
                    "methods": {"POST": '{"threshold": 0.03, "dataset": 1}'},
                },
                "monitor": {
                    "url": base + "monitor/",
                    "methods": {
                        "GET": "A/B/C 라인 현재 상태·추이",
                        "POST (monitor/tick/)": "시뮬레이션 측정값 1회 생성",
                    },
                },
                "model_compare": {
                    "url": base + "model/compare/",
                    "methods": {"POST": '{"threshold": 0.03, "dataset": 1} - 모델별 교차검증 비교'},
                },
                "model_history": {
                    "url": base + "model/history/",
                    "methods": {"GET": "학습 이력"},
                },
                "ai_anomalies": {
                    "url": base + "ai/anomalies/",
                    "methods": {"GET": "?method=zscore|iforest&threshold=3&line=&dataset="},
                },
                "ai_forecast": {
                    "url": base + "ai/forecast/",
                    "methods": {"GET": "?days=7&line=&dataset="},
                },
                "model_predict": {
                    "url": base + "model/predict/",
                    "methods": {
                        "POST": '{"line": "A", "produced_qty": 700, "date": "2026-03-02"}',
                        "GET": "현재 모델 정보",
                    },
                },
            }
        )


class UploadView(APIView):
    def get(self, request):
        return Response(DatasetSerializer(Dataset.objects.all(), many=True).data)

    def post(self, request):
        f = request.FILES.get("file")
        if f is None:
            return Response(
                {"error": "multipart 필드 'file'에 CSV 파일을 첨부하세요."}, status=400
            )
        if f.size > settings.MAX_UPLOAD_BYTES:
            return Response(
                {"error": "파일이 너무 큽니다."},
                status=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            )
        try:
            df = parse_and_validate(f.read())
        except CSVValidationError as exc:
            return Response({"error": exc.message, "details": exc.details}, status=400)

        with transaction.atomic():
            ds = Dataset.objects.create(filename=f.name[:255], row_count=len(df))
            ProductionRecord.objects.bulk_create(
                [ProductionRecord(dataset=ds, **r) for r in df.to_dict("records")],
                batch_size=1000,
            )
        return Response(DatasetSerializer(ds).data, status=status.HTTP_201_CREATED)


class AnalysisView(APIView):
    def get(self, request):
        q = AnalysisQuerySerializer(data=request.query_params)
        q.is_valid(raise_exception=True)
        p = q.validated_data
        ds, err = _resolve_dataset(p.get("dataset"))
        if err:
            return err
        df = analysis.load_frame(ds.id, p.get("line"), p.get("start"), p.get("end"))
        out = analysis.aggregate(df, p["group_by"], p["period"])
        return Response(
            {"dataset": ds.id, "group_by": p["group_by"], "period": p["period"], **out}
        )


class TrainView(APIView):
    def post(self, request):
        s = TrainSerializer(data=request.data)
        s.is_valid(raise_exception=True)
        ds, err = _resolve_dataset(s.validated_data.get("dataset"))
        if err:
            return err
        df = analysis.load_frame(ds.id)
        try:
            info = ml.train(
                df, ds.id, s.validated_data["threshold"], s.validated_data["model_type"]
            )
        except ml.ModelError as exc:
            return Response({"error": str(exc)}, status=400)
        return Response(info, status=status.HTTP_201_CREATED)


class CompareView(APIView):
    def post(self, request):
        s = CompareSerializer(data=request.data)
        s.is_valid(raise_exception=True)
        ds, err = _resolve_dataset(s.validated_data.get("dataset"))
        if err:
            return err
        try:
            out = ml.compare(analysis.load_frame(ds.id), s.validated_data["threshold"])
        except ml.ModelError as exc:
            return Response({"error": str(exc)}, status=400)
        return Response({"dataset": ds.id, **out})


class HistoryView(APIView):
    def get(self, request):
        return Response(ml.history())


class AnomalyView(APIView):
    def get(self, request):
        q = AnomalyQuerySerializer(data=request.query_params)
        q.is_valid(raise_exception=True)
        p = q.validated_data
        ds, err = _resolve_dataset(p.get("dataset"))
        if err:
            return err
        df = analysis.load_frame(ds.id, p.get("line"))
        out = insights.anomalies(df, p.get("line"), p["method"], p["threshold"])
        return Response({"dataset": ds.id, **out})


class ForecastView(APIView):
    def get(self, request):
        q = ForecastQuerySerializer(data=request.query_params)
        q.is_valid(raise_exception=True)
        p = q.validated_data
        ds, err = _resolve_dataset(p.get("dataset"))
        if err:
            return err
        df = analysis.load_frame(ds.id, p.get("line"))
        return Response({"dataset": ds.id, **insights.forecast(df, p.get("line"), p["days"])})


class PredictView(APIView):
    def get(self, request):
        """Info about the currently trained model."""
        try:
            return Response(ml.model_info())
        except ml.ModelError as exc:
            return Response({"error": str(exc)}, status=404)

    def post(self, request):
        s = PredictSerializer(data=request.data)
        s.is_valid(raise_exception=True)
        try:
            return Response(ml.predict(**s.validated_data))
        except ml.ModelError as exc:
            code = 404 if "학습된 모델이 없습니다" in str(exc) else 400
            return Response({"error": str(exc)}, status=code)


class MonitorView(APIView):
    """GET: 3개 라인의 현재 상태 + 최근 추이."""

    def get(self, request):
        return Response(monitor.snapshot())


class MonitorTickView(APIView):
    """POST: 시뮬레이터가 측정값을 1회 생성 (화면의 '시뮬레이션' 토글이 주기적으로 호출)."""

    def post(self, request):
        rows = monitor.simulate_tick()
        return Response({"created": len(rows)}, status=status.HTTP_201_CREATED)
