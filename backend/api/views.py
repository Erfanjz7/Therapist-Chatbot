from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from .serializers import TweetSerializer
from .utils import DepressionPredictionView
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from transformers import AutoModelForSequenceClassification
import random  
import os  
import time  
import math  
import numpy as np 
import logging  

# بارگذاری مدل و توکنایزر
try:
    # مدل قبلی
    tokenizer_old = AutoTokenizer.from_pretrained("D:/hartmann")  
    model_old = AutoModelForSequenceClassification.from_pretrained("D:/hartmann")  
    tokenizer_old2 = AutoTokenizer.from_pretrained("D:/Model_2")  
    model_old2 = AutoModelForSequenceClassification.from_pretrained("D:/Model_2") 
    # مدل جدید
    tokenizer_new = AutoTokenizer.from_pretrained("D:/Model_1")
    model_new = AutoModelForSequenceClassification.from_pretrained("D:/Model_1")  

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_old.to(device)
    model_old2.to(device)
    model_new.to(device)
except Exception as e:
    print(f"Error loading model or tokenizer: {e}")
    model_old = None
    model_old2 = None
    model_new = None
    tokenizer_old = None
    tokenizer_old2 = None
    tokenizer_new = None

# تعریف دسته‌بندی افسردگی
depressed_labels = ['sadness', 'fear']

def predict_with_two_models(text):
    if model_old is None or model_old2 is None or model_new is None or tokenizer_old is None or tokenizer_old2 is None or tokenizer_new is None:
        return "Models not loaded properly", 0  # اگر مدل‌ها بارگذاری نشده باشند، پیامی داده می‌شود.
    
    # اگر طول متن کمتر از 16000 کاراکتر باشد
    if len(text) <= 16000:
        # پیش‌بینی با مدل قبلی (برای استخراج احساسات)
        inputs_old = tokenizer_old(text, return_tensors="pt", truncation=True, padding=True)
        inputs_old = {k: v.to(device) for k, v in inputs_old.items()}
        
        with torch.no_grad():
            outputs_old = model_old(**inputs_old)
            logits_old = outputs_old.logits
            probs_old = F.softmax(logits_old, dim=-1)[0]
        
        # استخراج احساسات از مدل اول
        emotions = probs_old.tolist()  # به طور فرضی، شما می‌خواهید احساسات را اینطور استخراج کنید
        
        # ارسال متن و احساسات به مدل دوم (old2)
        inputs_old2 = tokenizer_old2(text + " " + str(emotions), return_tensors="pt", truncation=True, padding=True)
        inputs_old2 = {k: v.to(device) for k, v in inputs_old2.items()}
        
        with torch.no_grad():
            outputs_old2 = model_old2(**inputs_old2)
            logits_old2 = outputs_old2.logits
            probs_old2 = F.softmax(logits_old2, dim=-1)[0]
        
        result_old2 = model_old2.config.id2label[torch.argmax(probs_old2).item()]
        confidence_old2 = probs_old2[torch.argmax(probs_old2)].item() * 100
        
        return result_old2, confidence_old2
    else:
        # اگر طول متن بیشتر از 16000 باشد، به مدل جدید ارسال می‌شود
        inputs_new = tokenizer_new(text, return_tensors="pt", truncation=True, padding=True)
        inputs_new = {k: v.to(device) for k, v in inputs_new.items()}
        
        with torch.no_grad():
            outputs_new = model_new(**inputs_new)
            logits_new = outputs_new.logits
            probs_new = F.softmax(logits_new, dim=-1)[0]
        
        result_new = model_new.config.id2label[torch.argmax(probs_new).item()]
        confidence_new = probs_new[torch.argmax(probs_new)].item() * 100
        
        return result_new, confidence_new


# 

class DepressionPredictionsView(APIView):
    def post(self, request):
        # استفاده از سریالایزر برای اعتبارسنجی داده‌ها
        serializer = TweetSerializer(data=request.data)
        
        if not serializer.is_valid():
            return Response({"error": "Invalid data"}, status=status.HTTP_400_BAD_REQUEST)

        tweet_text = serializer.validated_data['tweet']
        
        # 
        prediction, confidence = predict_with_two_models(tweet_text)
        
        return Response({
            "prediction": prediction,
            "confidence": confidence,
            "message": f"Prediction made with {confidence:.2f}% confidence."
        }, status=status.HTTP_200_OK)
