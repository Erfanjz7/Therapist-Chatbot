from django.db import models

class Tweet(models.Model):
    tweet_text = models.CharField(max_length=5000)  # متن توییت
    prediction = models.CharField(max_length=50)    # پیش‌بینی (Depressed / Not Depressed)
    confidence = models.FloatField()                # میزان اعتماد مدل
    created_at = models.DateTimeField(auto_now_add=True)  # زمان ارسال

    def __str__(self):
        return f"Tweet: {self.tweet_text[:30]}... | Prediction: {self.prediction}"
