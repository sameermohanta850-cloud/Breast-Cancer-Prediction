from django.db import models


class IrisModel(models.Model):
    SL = models.FloatField()
    SW = models.FloatField()
    PL = models.FloatField()
    PW = models.FloatField()
    flowers = models.CharField(max_length=50)

    def __str__(self):
        return self.flowers


class BreastCancerPrediction(models.Model):
    age = models.CharField(max_length=16)
    menopause = models.CharField(max_length=16)
    tumor_size = models.CharField(max_length=16)
    inv_nodes = models.CharField(max_length=16)
    node_caps = models.CharField(max_length=8)
    deg_malig = models.IntegerField()
    breast = models.CharField(max_length=16)
    breast_quad = models.CharField(max_length=24)
    irradiat = models.CharField(max_length=8)
    prediction_label = models.CharField(max_length=64)
    is_recurrence = models.BooleanField(default=False)
    risk_score = models.FloatField()
    model_name = models.CharField(max_length=64, default="GradientBoostingRegressor")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.prediction_label} ({self.age}, {self.tumor_size}) - {self.risk_score:.2f}"
