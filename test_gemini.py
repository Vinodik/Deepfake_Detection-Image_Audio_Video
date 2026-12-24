import os
import requests
import base64
import json

api_key = os.environ.get('GEMINI_API_KEY', '')
url = f'https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent?key={api_key}'

with open('static/samples/sample_deepfake_image.jpg', 'rb') as f:
    b64_img = base64.b64encode(f.read()).decode('utf-8')

prompt = (
    "You are a Senior Digital Media Forensics Expert. Analyze this image to determine if it is AUTHENTIC "
    "(genuine, unmanipulated real photo) or DEEPFAKE (AI-generated, face-swapped, synthetic, or manipulated).\n"
    "Return ONLY a JSON object with keys: verdict (AUTHENTIC or DEEPFAKE), confidence (number 75-99), "
    "explanation (string), facial_artifacts (string), frequency_anomalies (string), verdict_reason (string)."
)

payload = {
    'contents': [{
        'parts': [
            {'text': prompt},
            {'inlineData': {'mimeType': 'image/jpeg', 'data': b64_img}}
        ]
    }],
    'generationConfig': {
        'responseMimeType': 'application/json'
    }
}

r = requests.post(url, json=payload)
print('Status:', r.status_code)
if r.status_code == 200:
    print('Response:', r.json()['candidates'][0]['content']['parts'][0]['text'])
else:
    print('Error:', r.text)
