from django.urls import path
from .views import form_view, predict_view

urlpatterns = [
    path('', form_view, name='form'),
    path('predict/', predict_view, name='predict'),
]
