from django.urls import path

from . import views

urlpatterns = [
    path('', views.IndexView.as_view()),
    path('uploads/', views.UploadView.as_view()),
    path('analysis/', views.AnalysisView.as_view()),
    path('model/train/', views.TrainView.as_view()),
    path('model/predict/', views.PredictView.as_view()),
]
