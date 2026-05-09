from rest_framework import serializers

class TweetSerializer(serializers.Serializer):
    tweet = serializers.CharField(max_length=5000)  # حداکثر طول توییت
