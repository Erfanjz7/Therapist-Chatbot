from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from .serializers import TweetSerializer
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# بارگذاری مدل و توکنایزر
try:
    tokenizer = AutoTokenizer.from_pretrained("D:/hartmann")  # مسیر توکنایزر خود را وارد کنید
    model = AutoModelForSequenceClassification.from_pretrained("D:/hartmann")  # مسیر مدل خود را وارد کنید
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
except Exception as e:
    print(f"Error loading model or tokenizer: {e}")
    model = None
    tokenizer = None

# تعریف دسته‌بندی افسردگی
depressed_labels = ['sadness', 'fear' , 'anger' , 'disgust']

def predict_depression(text):
    if model is None or tokenizer is None:
        return "Model not loaded properly", 0  # اگر مدل بارگذاری نشد، پیامی به کاربر داده می‌شود.
    
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = F.softmax(logits, dim=-1)[0]

    # پیدا کردن کلاس با بیشترین احتمال
    pred_index = torch.argmax(probs).item()
    pred_label = model.config.id2label[pred_index]

    # تبدیل به Depressed / Not Depressed
    if pred_label in depressed_labels:
        return "Depressed", probs[pred_index].item()
    else:
        return "Not Depressed", probs[pred_index].item()

class DepressionPredictionView(APIView):
    def post(self, request):
        # استفاده از سریالایزر برای اعتبارسنجی داده‌ها
        serializer = TweetSerializer(data=request.data)
        
        if not serializer.is_valid():
            return Response({"error": "Invalid data"}, status=status.HTTP_400_BAD_REQUEST)

        tweet_text = serializer.validated_data['tweet']
        
        # پیش‌بینی با مدل
        prediction, confidence = predict_depression(tweet_text)
        
        return Response({
            "prediction": prediction,
            "confidence": confidence,
            "message": f"Prediction made with {confidence*100:.2f}% confidence."
        }, status=status.HTTP_200_OK)
