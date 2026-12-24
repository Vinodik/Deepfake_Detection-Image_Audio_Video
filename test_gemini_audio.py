import os
import requests
import base64
import json

api_key = os.environ.get('GEMINI_API_KEY', '')
url = f'https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent?key={api_key}'

with open('static/samples/sample_real_voice.wav', 'rb') as f:
    b64_aud = base64.b64encode(f.read()).decode('utf-8')

prompt = (
    "You are an Acoustic Speech Forensics Expert. Analyze this audio clip to determine if it is AUTHENTIC "
    "(genuine natural human voice) or DEEPFAKE (AI synthetic voice, TTS, cloned speech, or voice conversion).\n"
    "Return ONLY a JSON object with keys: verdict (AUTHENTIC or DEEPFAKE), confidence (number 75-99), "
    "explanation (string), vocal_artifacts (string), acoustic_anomalies (string), verdict_reason (string)."
)

payload = {
    'contents': [{
        'parts': [
            {'text': prompt},
            {'inlineData': {'mimeType': 'audio/wav', 'data': b64_aud}}
        ]
    }],
    'generationConfig': {
        'responseMimeType': 'application/json'
    }
}

r = requests.post(url, json=payload)
print('Status:', r.status_code)
if r.status_code == 200:
    print('Audio Response:', r.json()['candidates'][0]['content']['parts'][0]['text'])
else:
    print('Error:', r.text)
