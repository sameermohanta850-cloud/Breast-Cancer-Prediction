import json
from django.db import OperationalError, ProgrammingError
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST

from .ml_service import (
    FIELD_CONFIGS,
    SAMPLE_PROFILES,
    load_breast_cancer_model,
    predict_recurrence,
)
from .models import BreastCancerPrediction


def _build_field_rows(selected_values):
    return [
        {**cfg, "selected": str(selected_values.get(cfg["name"], ""))}
        for cfg in FIELD_CONFIGS
    ]


def _home_context(selected_values, model_status, error_message=None):
    try:
        total_predictions = BreastCancerPrediction.objects.count()
    except (OperationalError, ProgrammingError):
        total_predictions = 0

    return {
        "model_status": model_status,
        "fields": _build_field_rows(selected_values),
        "samples_json": json.dumps(SAMPLE_PROFILES),
        "total_predictions": total_predictions,
        "error_message": error_message,
    }


def home(request):
    """Front page with the 9-field Breast Cancer prediction form."""
    _, model_status = load_breast_cancer_model()
    selected_values = dict(SAMPLE_PROFILES["low"])
    return render(request, "home.html", _home_context(selected_values, model_status))


def predict_view(request):
    """Handle form submission and render result.html."""
    if request.method != "POST":
        return redirect("home")

    model, model_status = load_breast_cancer_model()
    selected_values = {
        cfg["name"]: request.POST.get(cfg["name"], "").strip()
        for cfg in FIELD_CONFIGS
    }

    if not model_status["ready"]:
        return render(
            request,
            "home.html",
            _home_context(selected_values, model_status, error_message=model_status["error"]),
        )

    try:
        result = predict_recurrence(selected_values, model=model)
    except Exception as exc:
        return render(
            request,
            "home.html",
            _home_context(selected_values, model_status, error_message=str(exc)),
        )

    db_pending = False
    try:
        BreastCancerPrediction.objects.create(
            age=result["cleaned"]["age"],
            menopause=result["cleaned"]["menopause"],
            tumor_size=result["cleaned"]["tumor_size"],
            inv_nodes=result["cleaned"]["inv_nodes"],
            node_caps=result["cleaned"]["node_caps"],
            deg_malig=result["cleaned"]["deg_malig"],
            breast=result["cleaned"]["breast"],
            breast_quad=result["cleaned"]["breast_quad"],
            irradiat=result["cleaned"]["irradiat"],
            prediction_label=result["label"],
            is_recurrence=result["is_recurrence"],
            risk_score=result["risk_score"],
            model_name=result["model_name"],
        )
    except (OperationalError, ProgrammingError):
        db_pending = True

    return render(
        request,
        "result.html",
        {
            "result": result,
            "db_pending": db_pending,
        },
    )


def history_view(request):
    """Display saved predictions and notebook summary."""
    db_pending = False
    try:
        predictions = list(BreastCancerPrediction.objects.all()[:100])
        total_count = BreastCancerPrediction.objects.count()
        recurrence_count = BreastCancerPrediction.objects.filter(is_recurrence=True).count()
    except (OperationalError, ProgrammingError):
        db_pending = True
        predictions = []
        total_count = 0
        recurrence_count = 0

    return render(
        request,
        "history.html",
        {
            "db_pending": db_pending,
            "predictions": predictions,
            "total_count": total_count,
            "recurrence_count": recurrence_count,
            "no_recurrence_count": total_count - recurrence_count,
        },
    )


@require_POST
def delete_prediction(request, pk):
    try:
        record = get_object_or_404(BreastCancerPrediction, pk=pk)
        record.delete()
    except (OperationalError, ProgrammingError):
        pass
    return redirect("history")
