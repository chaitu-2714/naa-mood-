from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('dashboard/', views.dashboard, name='dashboard'),
    path('record/', views.record_mood, name='record_mood'),
    path('timeline/', views.timeline, name='timeline'),
    path('api/capture/', views.process_facial_expression, name='process_facial_expression'),
    path('save-emoji/', views.save_emoji_mood, name='save_emoji_mood'),
    path('entry/<int:pk>/', views.entry_detail, name='entry_detail'),
    path('export/csv/', views.export_csv, name='export_csv'),
    path('export/json/', views.export_json, name='export_json'),
    path('live-detect-emotion/', views.live_detect_emotion, name='live_detect_emotion'),
]
