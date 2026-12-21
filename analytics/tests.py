import random
import shutil
import tempfile
from datetime import date, timedelta
from pathlib import Path

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import override_settings
from rest_framework.test import APITestCase

HEADER = 'date,line,produced_qty,defect_qty\n'


def make_csv(rows, header=HEADER):
    return SimpleUploadedFile('prod.csv', (header + ''.join(rows)).encode('utf-8'), content_type='text/csv')


def synthetic_rows(n=120, seed=1):
    rnd = random.Random(seed)
    start, rows = date(2026, 1, 1), []
    for i in range(n):
        line = 'A' if i % 2 == 0 else 'B'
        produced = rnd.randint(500, 1000)
        rate = 0.08 if line == 'B' else 0.01          # line B is clearly worse
        defects = int(produced * rate * rnd.uniform(0.7, 1.3))
        rows.append(f'{start + timedelta(days=i // 2)},{line},{produced},{defects}\n')
    return rows


class BaseCase(APITestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        ctx = override_settings(MODEL_DIR=self.tmp)
        ctx.enable()
        self.addCleanup(ctx.disable)

    def upload(self, rows, **kw):
        return self.client.post('/api/uploads/', {'file': make_csv(rows, **kw)}, format='multipart')


class UploadTests(BaseCase):
    def test_valid_upload(self):
        r = self.upload(['2026-01-01,A,100,5\n', '2026-01-02,B,200,0\n'])
        self.assertEqual(r.status_code, 201)
        self.assertEqual(r.data['row_count'], 2)
        self.assertEqual(len(self.client.get('/api/uploads/').data), 1)

    def test_missing_columns(self):
        r = self.upload(['2026-01-01,A,100\n'], header='date,line,produced_qty\n')
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.data['details'][0]['missing_columns'], ['defect_qty'])

    def test_header_case_and_whitespace_tolerated(self):
        r = self.upload(['2026-01-01,A,100,5\n'], header=' Date, LINE ,Produced_Qty,Defect_Qty\n')
        self.assertEqual(r.status_code, 201)

    def test_row_errors_are_reported_and_nothing_saved(self):
        r = self.upload(['2026-01-01,A,100,5\n', 'bad,A,100,5\n', '2026-01-03,A,10,20\n', '2026-01-04,,x,1\n'])
        self.assertEqual(r.status_code, 400)
        rows = {(e['row'], e['field']) for e in r.data['details']}
        self.assertEqual(rows, {(3, 'date'), (4, 'defect_qty'), (5, 'line'), (5, 'produced_qty')})
        self.assertEqual(len(self.client.get('/api/uploads/').data), 0)

    def test_no_file_and_empty(self):
        self.assertEqual(self.client.post('/api/uploads/', {}, format='multipart').status_code, 400)
        self.assertEqual(self.upload([]).status_code, 400)

    def test_cp949_encoding(self):
        raw = (HEADER + '2026-01-01,1라인,100,5\n').encode('cp949')
        r = self.client.post('/api/uploads/', {'file': SimpleUploadedFile('k.csv', raw)}, format='multipart')
        self.assertEqual(r.status_code, 201)


class AnalysisTests(BaseCase):
    def setUp(self):
        super().setUp()
        self.upload([
            '2026-01-05,A,100,10\n', '2026-01-06,A,100,0\n',   # Mon/Tue same ISO week
            '2026-01-12,A,200,10\n', '2026-02-01,B,50,5\n',
        ])

    def test_by_line_and_month(self):
        r = self.client.get('/api/analysis/?period=month')
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.data['summary'], {'produced_qty': 450, 'defect_qty': 25, 'defect_rate': round(25 / 450, 6)})
        jan_a = next(x for x in r.data['results'] if x['line'] == 'A' and x['period'] == '2026-01')
        self.assertEqual((jan_a['produced_qty'], jan_a['defect_qty'], jan_a['defect_rate']), (400, 20, 0.05))

    def test_group_by_line_only(self):
        r = self.client.get('/api/analysis/?group_by=line')
        self.assertEqual([x['line'] for x in r.data['results']], ['A', 'B'])
        self.assertNotIn('period', r.data['results'][0])

    def test_weekly_and_filters(self):
        r = self.client.get('/api/analysis/?group_by=period&period=week&line=A&start=2026-01-01&end=2026-01-31')
        self.assertEqual([(x['period'], x['produced_qty']) for x in r.data['results']],
                         [('2026-01-05', 200), ('2026-01-12', 200)])

    def test_validation_and_empty(self):
        self.assertEqual(self.client.get('/api/analysis/?group_by=foo').status_code, 400)
        self.assertEqual(self.client.get('/api/analysis/?period=year').status_code, 400)
        self.assertEqual(self.client.get('/api/analysis/?dataset=999').status_code, 404)
        r = self.client.get('/api/analysis/?line=ZZ')
        self.assertEqual(r.data['results'], [])
        self.assertEqual(r.data['summary']['defect_rate'], 0.0)


class PredictTests(BaseCase):
    def test_predict_without_model(self):
        r = self.client.post('/api/model/predict/', {'line': 'A', 'produced_qty': 500, 'date': '2026-03-01'}, format='json')
        self.assertEqual(r.status_code, 404)

    def test_train_and_predict(self):
        self.upload(synthetic_rows())
        r = self.client.post('/api/model/train/', {'threshold': 0.04}, format='json')
        self.assertEqual(r.status_code, 201, r.data)
        self.assertEqual(r.data['lines'], ['A', 'B'])
        self.assertGreater(r.data['metrics']['accuracy'], 0.9)

        def p(line):
            return self.client.post('/api/model/predict/', {'line': line, 'produced_qty': 700, 'date': '2026-03-02'}, format='json')
        a, b = p('A'), p('B')
        self.assertEqual((a.status_code, b.status_code), (200, 200))
        self.assertLess(a.data['defect_probability'], 0.5)
        self.assertGreater(b.data['defect_probability'], 0.5)
        self.assertTrue(b.data['predicted_defect'])
        self.assertEqual(self.client.get('/api/model/predict/').data['dataset_id'], r.data['dataset_id'])

    def test_unknown_line_and_bad_input(self):
        self.upload(synthetic_rows())
        self.client.post('/api/model/train/', {'threshold': 0.04}, format='json')
        r = self.client.post('/api/model/predict/', {'line': 'Z', 'produced_qty': 700, 'date': '2026-03-02'}, format='json')
        self.assertEqual(r.status_code, 400)
        r = self.client.post('/api/model/predict/', {'line': 'A', 'produced_qty': -1, 'date': 'x'}, format='json')
        self.assertEqual(r.status_code, 400)

    def test_train_errors(self):
        self.assertEqual(self.client.post('/api/model/train/', {}, format='json').status_code, 404)  # no data
        self.upload(['2026-01-01,A,100,5\n'] * 3)
        self.assertEqual(self.client.post('/api/model/train/', {}, format='json').status_code, 400)  # too few rows
        self.upload(synthetic_rows())
        r = self.client.post('/api/model/train/', {'threshold': 0.99}, format='json')           # single class
        self.assertEqual(r.status_code, 400)


class HomePageTests(BaseCase):
    def test_home_page(self):
        r = self.client.get('/')
        self.assertEqual(r.status_code, 200)
        self.assertContains(r, '생산 실적 분석')

    def test_api_index_redirects_browsers_but_not_clients(self):
        r = self.client.get('/api/', HTTP_ACCEPT='text/html,application/xhtml+xml,*/*;q=0.8')
        self.assertRedirects(r, '/', fetch_redirect_response=False)
        self.assertIn('uploads', self.client.get('/api/').json())
        r = self.client.get('/api/?format=json', HTTP_ACCEPT='text/html,application/xhtml+xml,*/*;q=0.8')
        self.assertIn('uploads', r.json())


class MonitorTests(APITestCase):
    def test_snapshot_has_three_lines_idle_without_data(self):
        r = self.client.get('/api/monitor/')
        self.assertEqual([l['line'] for l in r.data['lines']], ['A', 'B', 'C'])
        self.assertTrue(all(l['status'] == 'idle' for l in r.data['lines']))

    def test_tick_creates_reading_per_line_and_status_is_live(self):
        for _ in range(3):
            self.assertEqual(self.client.post('/api/monitor/tick/').status_code, 201)
        r = self.client.get('/api/monitor/')
        for l in r.data['lines']:
            self.assertEqual(len(l['series']), 3)
            self.assertIn(l['status'], ('running', 'idle'))

    def test_high_defect_rate_is_danger(self):
        from django.utils import timezone
        from analytics.models import LineReading
        LineReading.objects.create(line='A', recorded_at=timezone.now(), produced_qty=100, defect_qty=9)
        a = self.client.get('/api/monitor/').data['lines'][0]
        self.assertEqual((a['status'], a['quality']), ('running', 'danger'))
        alerts = {x['line']: x['type'] for x in self.client.get('/api/monitor/').data['alerts']}
        self.assertEqual(alerts, {'A': 'danger', 'B': 'idle', 'C': 'idle'})

    def test_monitor_page_renders(self):
        self.assertEqual(self.client.get('/monitor/').status_code, 200)

    def test_zero_output_is_idle(self):
        from django.utils import timezone
        from analytics.models import LineReading
        LineReading.objects.create(line='C', recorded_at=timezone.now(), produced_qty=0, defect_qty=0)
        c = self.client.get('/api/monitor/').data['lines'][2]
        self.assertEqual((c['status'], c['quality']), ('idle', None))


class ModelUpgradeTests(BaseCase):
    def setUp(self):
        super().setUp()
        self.upload(synthetic_rows())

    def test_train_each_model_type_and_importance(self):
        for mt in ('logistic', 'random_forest', 'gradient_boosting'):
            r = self.client.post('/api/model/train/', {'threshold': 0.04, 'model_type': mt}, format='json')
            self.assertEqual(r.status_code, 201, r.data)
            self.assertEqual(r.data['model_type'], mt)
            self.assertEqual({f['feature'] for f in r.data['feature_importance']},
                             {'line', 'produced_qty', 'weekday', 'month'})
            p = self.client.post('/api/model/predict/', {'line': 'B', 'produced_qty': 700, 'date': '2026-02-02'}, format='json')
            self.assertEqual(p.status_code, 200)
            self.assertTrue(p.data['predicted_defect'])  # line B is clearly worse

    def test_unknown_model_type_rejected(self):
        r = self.client.post('/api/model/train/', {'model_type': 'svm'}, format='json')
        self.assertEqual(r.status_code, 400)

    def test_compare_ranks_models(self):
        r = self.client.post('/api/model/compare/', {'threshold': 0.04}, format='json')
        self.assertEqual(r.status_code, 200, r.data)
        self.assertEqual(len(r.data['results']), 3)
        aucs = [x['roc_auc'] for x in r.data['results']]
        self.assertEqual(aucs, sorted(aucs, reverse=True))
        self.assertEqual(r.data['best'], r.data['results'][0]['model_type'])

    def test_compare_single_class_error(self):
        r = self.client.post('/api/model/compare/', {'threshold': 0.99}, format='json')
        self.assertEqual(r.status_code, 400)

    def test_history_versions(self):
        self.assertEqual(self.client.get('/api/model/history/').data, [])
        self.client.post('/api/model/train/', {'threshold': 0.04}, format='json')
        self.client.post('/api/model/train/', {'threshold': 0.04, 'model_type': 'random_forest'}, format='json')
        h = self.client.get('/api/model/history/').data
        self.assertEqual([i['version'] for i in h], [2, 1])
        self.assertEqual(h[0]['model_type'], 'random_forest')


class InsightTests(BaseCase):
    def rows(self, spike=True, trend=False):
        out = []
        for d in range(30):
            day = date(2026, 3, 1) + timedelta(days=d)
            rate = 0.02 + (0.002 * d if trend else 0)
            out.append(f'{day},A,1000,{int(1000 * rate)}\n')
            if spike and d == 20:
                out[-1] = f'{day},A,1000,300\n'
        return out

    def test_zscore_finds_spike(self):
        self.upload(self.rows())
        r = self.client.get('/api/ai/anomalies/')
        self.assertEqual(r.status_code, 200)
        self.assertEqual([a['date'] for a in r.data['anomalies']], ['2026-03-21'])
        self.assertEqual(r.data['anomalies'][0]['direction'], 'high')

    def test_iforest_runs_and_flat_data_has_no_zscore_anomaly(self):
        self.upload(self.rows())
        r = self.client.get('/api/ai/anomalies/?method=iforest')
        self.assertEqual(r.status_code, 200)
        self.assertIn('2026-03-21', [a['date'] for a in r.data['anomalies']])
        self.upload(self.rows(spike=False))
        self.assertEqual(self.client.get('/api/ai/anomalies/').data['anomalies'], [])

    def test_too_few_days_skipped_and_validation(self):
        self.upload(['2026-01-01,A,100,5\n', '2026-01-02,A,100,5\n'])
        r = self.client.get('/api/ai/anomalies/')
        self.assertEqual(r.data['skipped_lines'], ['A'])
        self.assertEqual(self.client.get('/api/ai/anomalies/?method=x').status_code, 400)
        self.assertEqual(self.client.get('/api/ai/forecast/?days=99').status_code, 400)

    def test_forecast_trend_up(self):
        self.upload(self.rows(spike=False, trend=True))
        r = self.client.get('/api/ai/forecast/?days=5')
        line = r.data['lines'][0]
        self.assertEqual(line['trend'], 'up')
        self.assertEqual(len(line['forecast']), 5)
        self.assertEqual(line['forecast'][0]['date'], '2026-03-31')
        self.assertGreater(line['forecast'][-1]['defect_rate'], line['forecast'][0]['defect_rate'])

    def test_forecast_flat_and_no_dataset(self):
        self.assertEqual(self.client.get('/api/ai/forecast/').status_code, 404)
        self.upload(self.rows(spike=False))
        self.assertEqual(self.client.get('/api/ai/forecast/').data['lines'][0]['trend'], 'flat')

    def test_ai_page_renders(self):
        r = self.client.get('/ai/')
        self.assertEqual(r.status_code, 200)
        self.assertContains(r, 'AI 분석')
