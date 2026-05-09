from django.urls import path

from .views import DepressionPredictionView

urlpatterns = [
    path('predict', DepressionPredictionView.as_view(), name='predict'),
]
