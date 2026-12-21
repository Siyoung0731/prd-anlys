from django.urls import path

from . import views

urlpatterns = [
    path('', views.IndexView.as_view()),
    path('uploads/', views.UploadView.as_view()),
    path('analysis/', views.AnalysisView.as_view()),
    path('model/train/', views.TrainView.as_view()),
    path('model/compare/', views.CompareView.as_view()),
    path('model/history/', views.HistoryView.as_view()),
    path('ai/anomalies/', views.AnomalyView.as_view()),
    path('ai/forecast/', views.ForecastView.as_view()),
    path('model/predict/', views.PredictView.as_view()),
    path('monitor/', views.MonitorView.as_view()),
    path('monitor/tick/', views.MonitorTickView.as_view()),
]
