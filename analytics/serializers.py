from rest_framework import serializers

from .analysis import PERIODS
from .models import Dataset


class DatasetSerializer(serializers.ModelSerializer):
    class Meta:
        model = Dataset
        fields = ['id', 'filename', 'row_count', 'uploaded_at']


class AnalysisQuerySerializer(serializers.Serializer):
    dataset = serializers.IntegerField(required=False)
    group_by = serializers.CharField(required=False, default='line,period')
    period = serializers.ChoiceField(choices=list(PERIODS), default='month')
    line = serializers.CharField(required=False)
    start = serializers.DateField(required=False)
    end = serializers.DateField(required=False)

    def validate_group_by(self, value):
        keys = [k.strip() for k in value.split(',') if k.strip()]
        bad = [k for k in keys if k not in ('line', 'period')]
        if bad:
            raise serializers.ValidationError(f"group_by는 'line', 'period'만 가능합니다: {bad}")
        return keys

    def validate(self, attrs):
        if attrs.get('start') and attrs.get('end') and attrs['start'] > attrs['end']:
            raise serializers.ValidationError('start는 end보다 늦을 수 없습니다.')
        return attrs


class TrainSerializer(serializers.Serializer):
    dataset = serializers.IntegerField(required=False)
    threshold = serializers.FloatField(required=False, default=0.03, min_value=0.0001, max_value=1.0)


class PredictSerializer(serializers.Serializer):
    line = serializers.CharField(max_length=50)
    produced_qty = serializers.IntegerField(min_value=1)
    date = serializers.DateField()
