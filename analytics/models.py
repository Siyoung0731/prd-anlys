from django.db import models


class Dataset(models.Model):
    """One uploaded production-result CSV file."""
    filename = models.CharField(max_length=255)
    row_count = models.PositiveIntegerField(default=0)
    uploaded_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-uploaded_at', '-id']

    def __str__(self):
        return f'{self.filename} ({self.row_count} rows)'


class ProductionRecord(models.Model):
    dataset = models.ForeignKey(Dataset, on_delete=models.CASCADE, related_name='records')
    date = models.DateField()
    line = models.CharField(max_length=50)
    produced_qty = models.PositiveIntegerField()
    defect_qty = models.PositiveIntegerField()

    class Meta:
        indexes = [models.Index(fields=['dataset', 'line', 'date'])]
