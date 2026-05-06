import os
import sys
import django
import requests

# Add current directory to path
sys.path.append(os.getcwd())

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'ai_mood_diary.settings')
django.setup()

def get_book_recommendations(emotion):
    mapping = {
        'Happy': 'happiness inspiration joy',
        'Sad': 'overcoming sadness hope resilience',
        'Angry': 'calm inner peace mindfulness',
        'Surprised': 'mystery adventure wonder',
        'Fear': 'courage strength overcoming fear',
        'Neutral': 'philosophy meditation zen'
    }
    
    query = mapping.get(emotion, 'interesting reads')
    url = f"https://www.googleapis.com/books/v1/volumes?q={query.replace(' ', '+')}&maxResults=3&orderBy=relevance&langRestrict=en"
    
    print(f"Testing URL: {url}")
    try:
        response = requests.get(url, timeout=10)
        print(f"Status Code: {response.status_code}")
        if response.status_code == 200:
            data = response.json()
            books_data = data.get('items', [])
            print(f"Found {len(books_data)} books")
            for item in books_data:
                info = item.get('volumeInfo', {})
                print(f"- {info.get('title')}")
            return books_data
        else:
            print(f"Error Response: {response.text}")
    except Exception as e:
        print(f"Exception: {e}")
    return []

get_book_recommendations('Happy')
