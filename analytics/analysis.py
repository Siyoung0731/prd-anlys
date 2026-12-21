"""pandas aggregation of production records."""
import pandas as pd

from .models import ProductionRecord

PERIODS = {'day': 'D', 'week': 'W-SUN', 'month': 'M'}


def load_frame(dataset_id, line=None, start=None, end=None) -> pd.DataFrame:
    qs = ProductionRecord.objects.filter(dataset_id=dataset_id)
    if line:
        qs = qs.filter(line=line)
    if start:
        qs = qs.filter(date__gte=start)
    if end:
        qs = qs.filter(date__lte=end)
    df = pd.DataFrame.from_records(qs.values('date', 'line', 'produced_qty', 'defect_qty'))
    if df.empty:
        return pd.DataFrame(columns=['date', 'line', 'produced_qty', 'defect_qty'])
    df['date'] = pd.to_datetime(df['date'])
    return df


def _period_label(dates: pd.Series, period: str) -> pd.Series:
    if period == 'day':
        return dates.dt.strftime('%Y-%m-%d')
    if period == 'week':  # ISO week, labelled by its Monday
        return (dates - pd.to_timedelta(dates.dt.weekday, unit='D')).dt.strftime('%Y-%m-%d')
    return dates.dt.strftime('%Y-%m')


def aggregate(df: pd.DataFrame, group_by=('line', 'period'), period='month') -> dict:
    total_produced = int(df['produced_qty'].sum()) if len(df) else 0
    total_defects = int(df['defect_qty'].sum()) if len(df) else 0
    summary = {
        'produced_qty': total_produced,
        'defect_qty': total_defects,
        'defect_rate': round(total_defects / total_produced, 6) if total_produced else 0.0,
    }
    if df.empty or not group_by:
        return {'summary': summary, 'results': []}

    df = df.assign(period=_period_label(df['date'], period))
    keys = [k for k in ('line', 'period') if k in group_by]
    g = (df.groupby(keys, as_index=False)[['produced_qty', 'defect_qty']].sum()
           .sort_values(keys).reset_index(drop=True))
    g['defect_rate'] = (g['defect_qty'] / g['produced_qty'].where(g['produced_qty'] > 0)).fillna(0).round(6)
    return {'summary': summary, 'results': g.to_dict(orient='records')}
