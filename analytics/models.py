from django.db import models

# 모델은 데이터의 모양만 정의. 이후 모든 단계가
# 이 두 테이블을 기준으로 움직입니다.


# Dataset 테이블
class Dataset(models.Model):
    """One uploaded production-result CSV file."""

    filename = models.CharField(max_length=255)
    row_count = models.PositiveIntegerField(default=0)
    uploaded_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-uploaded_at", "-id"]

    def __str__(self):
        return f"{self.filename} ({self.row_count} rows)"


# ProductionRecord 테이블 - Dataset 테이블과 1:N 관계
class ProductionRecord(models.Model):
    dataset = models.ForeignKey(
        Dataset, on_delete=models.CASCADE, related_name="records"
    )
    date = models.DateField()
    line = models.CharField(max_length=50)
    produced_qty = models.PositiveIntegerField()
    defect_qty = models.PositiveIntegerField()

    class Meta:
        indexes = [models.Index(fields=["dataset", "line", "date"])]


# LineReading 테이블 - 모니터링용 실시간 측정값 (CSV 업로드 데이터와는 별개)
class LineReading(models.Model):
    """One short-interval production reading of a line (written by the simulator/PLC feed)."""

    line = models.CharField(max_length=50)
    recorded_at = models.DateTimeField(db_index=True)
    produced_qty = models.PositiveIntegerField()
    defect_qty = models.PositiveIntegerField()

    class Meta:
        ordering = ["-recorded_at", "-id"]
        indexes = [models.Index(fields=["line", "-recorded_at"])]
