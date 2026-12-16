from django.contrib import admin
from .models import BreastCancerPrediction, IrisModel

admin.site.register(IrisModel)


@admin.register(BreastCancerPrediction)
class BreastCancerPredictionAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "prediction_label",
        "risk_score",
        "age",
        "tumor_size",
        "deg_malig",
        "irradiat",
        "created_at",
    )
    list_filter = ("is_recurrence", "deg_malig", "menopause", "irradiat")
    search_fields = ("prediction_label", "age", "tumor_size", "breast_quad")
