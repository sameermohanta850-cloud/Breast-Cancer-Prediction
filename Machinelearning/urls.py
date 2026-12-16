"""
URL configuration for Machinelearning project.
"""

from django.contrib import admin
from django.urls import path
from Predict import views

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", views.home, name="home"),
    path("predict/", views.predict_view, name="predict"),
    path("history/", views.history_view, name="history"),
    path("history/delete/<int:pk>/", views.delete_prediction, name="delete_prediction"),
]
