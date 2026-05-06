import base64
import os
import random
import io
import json
import requests
import numpy as np
import cv2
from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.contrib.auth.models import User
from django.db.models import Count
from .models import MoodEntry
from .music_data import MUSIC_RECOMMENDATIONS
from django.utils import timezone
from datetime import timedelta
from django.core.cache import cache
from concurrent.futures import ThreadPoolExecutor

# --- Global AI Model Loading ---
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
EMOTION_MODEL_PATH = os.path.join(MODEL_DIR, 'emotion-ferplus-8.onnx')
FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Load the network once globally for extreme performance
EMOTION_NET = None
if os.path.exists(EMOTION_MODEL_PATH):
    try:
        EMOTION_NET = cv2.dnn.readNetFromONNX(EMOTION_MODEL_PATH)
    except Exception as e:
        print(f"Failed to load global emotion model: {e}")

# Emotion to Diary template mapping with suggestions
DIARY_TEMPLATES = {
    'Happy': {
        'entries': [
            "Today was a wonderful day! I felt positive and full of energy, and everything seemed to go my way.",
            "A truly joyful day filled with smiles and laughter. My heart felt light and I was surrounded by good vibes.",
            "I felt very cheerful and optimistic today. My mind was clear and I felt ready to take on anything.",
            "The sun seemed to shine brighter today. I found gratitude in the small things and felt a deep sense of contentment.",
            "Woke up feeling fantastic and that energy stayed with me all day. It's amazing how a good mood changes everything!",
            "I feel like I'm on top of the world. Today was a reminder of why life is beautiful."
        ],
        'suggestions': [
            "Share this positive energy with a friend today!",
            "Journal about three things you're grateful for right now.",
            "Keep this momentum going by starting a new project or hobby.",
            "Take a moment to appreciate how far you've come."
        ]
    },
    'Sad': {
        'entries': [
            "Today felt a bit heavy and melancholic. I found myself reflecting on things and feeling a bit quiet.",
            "I was feeling low today and needed some time for self-care. It's okay to have days like this.",
            "It was one of those days where I felt a bit down and tired. I'm hoping tomorrow brings a bit more light.",
            "There was a soft sadness in the air today. I spent some time alone with my thoughts, processing my feelings.",
            "Feeling a bit disconnected and weary. It’s a quiet day for my soul, and I’m letting myself just be.",
            "Sometimes the heart needs to rain a little. Today was one of those rainy days inside."
        ],
        'suggestions': [
            "Be kind to yourself today. A warm cup of tea or a short walk might help.",
            "Listen to some soothing music or watch a comforting movie.",
            "Reach out to someone you trust if you feel like talking.",
            "Remember that it's okay not to be okay. This feeling will pass."
        ]
    },
    'Angry': {
        'entries': [
            "I felt quite frustrated and irritable today. Some things didn't go as planned and I felt on edge.",
            "Today was a challenging day that tested my patience. I felt a lot of internal tension.",
            "I felt overwhelmed with frustration at some points today. I need to find better ways to channel this energy.",
            "My blood was boiling a bit today. I felt a lot of friction with the world and struggled to stay calm.",
            "It was a high-tension day. I felt like I was constantly pushing against obstacles, and it left me feeling drained and annoyed.",
            "Frustration took the lead today. I’m trying to breathe through the anger and find my center again."
        ],
        'suggestions': [
            "Try a high-energy workout or some deep breathing exercises to release tension.",
            "Write down what's bothering you, then physically tear up the paper.",
            "Step away from the situation for a few minutes to regain your composure.",
            "Focus on what you can control and let go of what you can't."
        ]
    },
    'Surprised': {
        'entries': [
            "Something unexpected happened today and left me truly amazed! It was a day of surprises.",
            "Today caught me off guard with an unexpected event that I didn't see coming. It was quite a shock.",
            "I'm still processing the surprises that came my way today. The world has a way of keeping things interesting.",
            "An absolute curveball today! My plans were turned upside down in the most unexpected way.",
            "I was wide-eyed with astonishment today. Life definitely knows how to throw a surprise party when you least expect it.",
            "Today was a whirlwind of the unexpected. It’s a reminder that we never truly know what’s around the corner."
        ],
        'suggestions': [
            "Take a breath and process the new information before making any big decisions.",
            "Reflect on how this surprise might open up new opportunities.",
            "Share the news with someone who would appreciate the story.",
            "Stay curious and see where this new path leads."
        ]
    },
    'Fear': {
        'entries': [
            "I felt somewhat anxious and uneasy throughout the day. My mind was racing with worries.",
            "There were moments of apprehension and concern today that made me feel quite vulnerable.",
            "I was feeling a bit fearful and on edge today. I'm trying to stay grounded and calm.",
            "A bit of a shaky day. I felt uneasy about the future and found it hard to quiet the 'what-ifs' in my head.",
            "I felt a chill of anxiety today. It was one of those days where I felt small and the world felt very large and uncertain.",
            "Fear tried to take the wheel today. I’m working on acknowledging it without letting it drive."
        ],
        'suggestions': [
            "Focus on your breath: inhale for four, hold for four, exhale for four.",
            "Identify one small thing you can do right now to feel safer or more prepared.",
            "Talk through your worries with a friend or write them in a list.",
            "Remind yourself of a time you were brave in the past."
        ]
    },
    'Neutral': {
        'entries': [
            "A calm and steady day without too much emotional swing. It was nice to have some peace.",
            "Today was balanced and peaceful, just a regular day with a clear mind and no major ups or downs.",
            "I felt calm and collected throughout the day. It was a productive yet tranquil experience.",
            "The baseline of life is often underrated. Today was a solid, balanced day of quiet focus.",
            "Nothing major to report, and that’s a good thing. I felt steady, grounded, and present in the moment.",
            "A day of equilibrium. I moved through my tasks with a clear head and a centered heart."
        ],
        'suggestions': [
            "Use this calm energy to tackle a task you've been putting off.",
            "Try a short meditation to deepen your sense of balance.",
            "Notice the small, quiet details of your surroundings.",
            "It's a great time for some light reading or a creative project."
        ]
    }
}

def get_music_recommendations(emotion):
    """Fetch mood-appropriate tracks from Deezer API."""
    mapping = {
        'Happy': 'happy feel good upbeat',
        'Sad': 'melancholic sad soothing',
        'Angry': 'rock energetic aggressive',
        'Surprised': 'exciting modern wonder',
        'Neutral': 'lofi chill background'
    }
    
    try:
        # Deezer search for the emotion + 'hits' to get popular modern music
        search_query = f"{emotion} hits"
        response = requests.get(f"https://api.deezer.com/search?q={search_query}&limit=5", timeout=5)
        if response.status_code == 200:
            data = response.json().get('data', [])
            tracks = []
            for track in data:
                title = track['title']
                artist = track['artist']['name']
                # YouTube search link for convenience
                yt_link = f"https://www.youtube.com/results?search_query={title.replace(' ', '+')}+{artist.replace(' ', '+')}"
                tracks.append({
                    'title': title,
                    'artist': artist,
                    'preview': track.get('preview', ''),
                    'yt_link': yt_link
                })
            return tracks if tracks else ["Walking on Sunshine - Katrina & The Waves"]
    except:
        pass
    
    # Fallback if API fails
    return [{'title': 'Vibe Check', 'artist': 'Mood Diary', 'yt_link': 'https://www.youtube.com'}]

def get_inspirational_quote(emotion):
    """Fetch a mood-appropriate quote from ZenQuotes API or fallback."""
    try:
        # ZenQuotes has a 'random' endpoint, but we can filter by keyword if we had a key
        # For free tier, we get a random quote and check if it fits or just use it
        response = requests.get("https://zenquotes.io/api/random", timeout=5)
        if response.status_code == 200:
            data = response.json()[0]
            return f"{data['q']} — {data['a']}"
    except:
        pass
    
    # Fallback quotes if API fails
    fallbacks = {
        'Happy': "Happiness is not something ready-made. It comes from your own actions. — Dalai Lama",
        'Sad': "The greatest glory in living lies not in never falling, but in rising every time we fall. — Nelson Mandela",
        'Angry': "For every minute you are angry you lose sixty seconds of happiness. — Ralph Waldo Emerson",
        'Surprised': "The important thing is not to stop questioning. Curiosity has its own reason for existing. — Albert Einstein",
        'Fear': "Courage is not the absence of fear, but rather the assessment that something else is more important than fear. — Franklin D. Roosevelt",
        'Neutral': "Peace comes from within. Do not seek it without. — Buddha"
    }
    return fallbacks.get(emotion, "Believe you can and you're halfway there.")

# Fallback books in case API quota is exceeded
FALLBACK_BOOKS = {
    'Happy': [
        {
            'title': 'The Secret Garden (Full Read)',
            'authors': ['Frances Hodgson Burnett'],
            'page_count': 'Full Book',
            'description': 'A beautiful story of healing, joy, and the magic of nature.',
            'thumbnail': 'https://m.media-amazon.com/images/I/918s+Yp9VHL._AC_UF1000,1000_QL80_.jpg',
            'preview_link': 'https://www.gutenberg.org/ebooks/17396',
            'purchase_link': 'https://www.gutenberg.org/ebooks/17396'
        },
        {
            'title': 'The Enchanted April (Full Read)',
            'authors': ['Elizabeth von Arnim'],
            'page_count': 'Full Book',
            'description': 'A joyful tale of four women who find happiness and rejuvenation in Italy.',
            'thumbnail': 'https://m.media-amazon.com/images/I/51H-v0yZp8L._SY445_SX342_.jpg',
            'preview_link': 'https://www.gutenberg.org/ebooks/16380',
            'purchase_link': 'https://www.gutenberg.org/ebooks/16380'
        },
        {
            'title': 'Pollyanna (Full Read)',
            'authors': ['Eleanor H. Porter'],
            'page_count': 'Full Book',
            'description': 'The classic story of a girl who plays the "Glad Game" to find happiness everywhere.',
            'thumbnail': 'https://m.media-amazon.com/images/I/41m9v6+m+XL._SY445_SX342_.jpg',
            'preview_link': 'https://www.gutenberg.org/ebooks/1450',
            'purchase_link': 'https://www.gutenberg.org/ebooks/1450'
        },
        {
            'title': 'A Room with a View (Full Read)',
            'authors': ['E.M. Forster'],
            'page_count': 'Full Book',
            'description': 'A charming and optimistic story about love and breaking social conventions.',
            'thumbnail': 'https://m.media-amazon.com/images/I/418Cg1lU4YL._SY445_SX342_.jpg',
            'preview_link': 'https://www.gutenberg.org/ebooks/2641',
            'purchase_link': 'https://www.gutenberg.org/ebooks/2641'
        },
        {
            'title': 'Pride and Prejudice (Full Read)',
            'authors': ['Jane Austen'],
            'page_count': 'Full Book',
            'description': 'A wit-filled classic that brings immense joy through its characters and romance.',
            'thumbnail': 'https://m.media-amazon.com/images/I/81I-u0X86XL._AC_UF1000,1000_QL80_.jpg',
            'preview_link': 'https://www.gutenberg.org/ebooks/1342',
            'purchase_link': 'https://www.gutenberg.org/ebooks/1342'
        }
    ],
    'Sad': [
        {
            'title': 'The Blue Castle (Full Read)',
            'authors': ['L.M. Montgomery'],
            'page_count': 'Full Book',
            'description': 'A beautiful story about finding courage and happiness in the face of sadness.',
            'thumbnail': 'https://m.media-amazon.com/images/I/719S98m6S6L._AC_UF1000,1000_QL80_.jpg',
            'preview_link': 'https://www.gutenberg.org/ebooks/67979',
            'purchase_link': 'https://www.gutenberg.org/ebooks/67979'
        },
        {
            'title': 'A Christmas Carol (Full Read)',
            'authors': ['Charles Dickens'],
            'page_count': 'Full Book',
            'description': 'A timeless tale of redemption and finding hope after a long period of sadness.',
            'thumbnail': 'https://m.media-amazon.com/images/I/51H-v0yZp8L._SY445_SX342_.jpg',
            'preview_link': 'https://www.gutenberg.org/ebooks/46',
            'purchase_link': 'https://www.gutenberg.org/ebooks/46'
        },
        {
            'title': 'The Story of My Life (Full Read)',
            'authors': ['Helen Keller'],
            'page_count': 'Full Book',
            'description': 'The inspiring autobiography of overcoming isolation and sadness.',
            'thumbnail': 'https://m.media-amazon.com/images/I/71p2mO0k2HL._AC_UF1000,1000_QL80_.jpg',
            'preview_link': 'https://www.gutenberg.org/ebooks/2397',
            'purchase_link': 'https://www.gutenberg.org/ebooks/2397'
        },
        {
            'title': 'Heidi (Full Read)',
            'authors': ['Johanna Spyri'],
            'page_count': 'Full Book',
            'description': 'A heartwarming story that brings comfort and joy in times of sadness.',
            'thumbnail': 'https://m.media-amazon.com/images/I/51p6y-f+K5L._SY445_SX342_.jpg',
            'preview_link': 'https://www.gutenberg.org/ebooks/1448',
            'purchase_link': 'https://www.gutenberg.org/ebooks/1448'
        },
        {
            'title': 'Silas Marner (Full Read)',
            'authors': ['George Eliot'],
            'page_count': 'Full Book',
            'description': 'A profound tale of finding love and redemption after deep emotional loss.',
            'thumbnail': 'https://m.media-amazon.com/images/I/418Cg1lU4YL._SY445_SX342_.jpg',
            'preview_link': 'https://www.gutenberg.org/ebooks/550',
            'purchase_link': 'https://www.gutenberg.org/ebooks/550'
        }
    ],
    'Angry': [
        {
            'title': 'Anger: Wisdom for Cooling the Flames',
            'authors': ['Thich Nhat Hanh'],
            'page_count': 224,
            'description': 'Buddhist wisdom on transforming anger into peace and understanding.',
            'thumbnail': 'https://m.media-amazon.com/images/I/41-rR5X60-L._SY445_SX342_.jpg',
            'preview_link': 'https://openlibrary.org/works/OL8534832W/Anger',
            'purchase_link': 'https://openlibrary.org/works/OL8534832W/Anger'
        },
        {
            'title': 'The Prince (Full Read)',
            'authors': ['Niccolò Machiavelli'],
            'page_count': 'Full Book',
            'description': 'A classic treatise on strategy and self-mastery.',
            'thumbnail': 'https://m.media-amazon.com/images/I/41-rR5X60-L._SY445_SX342_.jpg',
            'preview_link': 'https://www.gutenberg.org/ebooks/1232',
            'purchase_link': 'https://www.gutenberg.org/ebooks/1232'
        },
        {
            'title': 'Beyond Good and Evil (Full Read)',
            'authors': ['Friedrich Nietzsche'],
            'page_count': 'Full Book',
            'description': 'Exploring the origins of morality and personal strength.',
            'thumbnail': 'https://m.media-amazon.com/images/I/418Cg1lU4YL._SY445_SX342_.jpg',
            'preview_link': 'https://www.gutenberg.org/ebooks/4363',
            'purchase_link': 'https://www.gutenberg.org/ebooks/4363'
        },
        {
            'title': 'The Art of War (Full Read)',
            'authors': ['Sun Tzu'],
            'page_count': 'Full Book',
            'description': 'Ancient wisdom on strategy, control, and mastering challenges.',
            'thumbnail': 'https://m.media-amazon.com/images/I/51H-v0yZp8L._SY445_SX342_.jpg',
            'preview_link': 'https://www.gutenberg.org/ebooks/132',
            'purchase_link': 'https://www.gutenberg.org/ebooks/132'
        },
        {
            'title': 'The Prophet (Full Read)',
            'authors': ['Kahlil Gibran'],
            'page_count': 'Full Book',
            'description': 'Poetic wisdom on finding inner peace and understanding life.',
            'thumbnail': 'https://m.media-amazon.com/images/I/51I3yYwO6XL._SY445_SX342_.jpg',
            'preview_link': 'https://www.gutenberg.org/ebooks/58585',
            'purchase_link': 'https://www.gutenberg.org/ebooks/58585'
        },
        {
            'title': 'Meditation (Full Read)',
            'authors': ['Marcus Aurelius'],
            'page_count': 'Full Book',
            'description': 'Stoic reflections on maintaining composure and strength.',
            'thumbnail': 'https://m.media-amazon.com/images/I/51p6y-f+K5L._SY445_SX342_.jpg',
            'preview_link': 'https://www.gutenberg.org/ebooks/264',
            'purchase_link': 'https://www.gutenberg.org/ebooks/264'
        }
    ],
    'Surprised': [
        {
            'title': 'Blink',
            'authors': ['Malcolm Gladwell'],
            'page_count': 320,
            'description': 'Exploring the power of thinking without thinking and snap judgments.',
            'thumbnail': 'https://m.media-amazon.com/images/I/418Cg1lU4YL._SY445_SX342_.jpg',
            'preview_link': 'https://www.google.com/books/edition/_/K8Y8EAAAQBAJ?hl=en',
            'purchase_link': 'https://www.amazon.com/Blink-Power-Thinking-Without/dp/0316010669'
        },
        {
            'title': 'The Power of Habit',
            'authors': ['Charles Duhigg'],
            'page_count': 416,
            'description': 'Why we do what we do in life and business.',
            'thumbnail': 'https://m.media-amazon.com/images/I/81I-u0X86XL._AC_UF1000,1000_QL80_.jpg',
            'preview_link': 'https://www.google.com/books/edition/_/6X8WAwAAQBAJ?hl=en&gbpv=1',
            'purchase_link': 'https://www.amazon.com/Power-Habit-Why-What-Business/dp/081298160X'
        },
        {
            'title': 'Stumbling on Happiness',
            'authors': ['Daniel Gilbert'],
            'page_count': 336,
            'description': 'A fascinating look at how our brains perceive and seek happiness.',
            'thumbnail': 'https://m.media-amazon.com/images/I/71+v9V7B+5L._AC_UF1000,1000_QL80_.jpg',
            'preview_link': 'https://www.google.com/books/edition/_/f_Y8EAAAQBAJ?hl=en',
            'purchase_link': 'https://www.amazon.com/Stumbling-Happiness-Daniel-Gilbert/dp/1400077427'
        },
        {
            'title': 'The Tipping Point',
            'authors': ['Malcolm Gladwell'],
            'page_count': 304,
            'description': 'How little things can make a big difference.',
            'thumbnail': 'https://m.media-amazon.com/images/I/41-rR5X60-L._SY445_SX342_.jpg',
            'preview_link': 'https://www.google.com/books/edition/_/7X8WAwAAQBAJ?hl=en',
            'purchase_link': 'https://www.amazon.com/Tipping-Point-Little-Things-Difference/dp/0316346624'
        },
        {
            'title': 'Thinking, Fast and Slow',
            'authors': ['Daniel Kahneman'],
            'page_count': 499,
            'description': 'Explaining the two systems that drive the way we think.',
            'thumbnail': 'https://m.media-amazon.com/images/I/418Cg1lU4YL._SY445_SX342_.jpg',
            'preview_link': 'https://www.google.com/books/edition/_/6X8WAwAAQBAJ?hl=en&gbpv=1',
            'purchase_link': 'https://www.amazon.com/Thinking-Fast-Slow-Daniel-Kahneman/dp/0374533555'
        },
        {
            'title': 'Outliers',
            'authors': ['Malcolm Gladwell'],
            'page_count': 304,
            'description': 'The story of success and what makes high-achievers different.',
            'thumbnail': 'https://m.media-amazon.com/images/I/719S98m6S6L._AC_UF1000,1000_QL80_.jpg',
            'preview_link': 'https://www.google.com/books/edition/_/7X8WAwAAQBAJ?hl=en',
            'purchase_link': 'https://www.amazon.com/Outliers-Story-Success-Malcolm-Gladwell/dp/0316017930'
        }
    ],
    'Fear': [
        {
            'title': 'Feel the Fear and Do It Anyway',
            'authors': ['Susan Jeffers'],
            'page_count': 240,
            'description': 'Dynamic techniques for turning fear into power and action.',
            'thumbnail': 'https://m.media-amazon.com/images/I/51I3yYwO6XL._SY445_SX342_.jpg',
            'preview_link': 'https://www.google.com/books/edition/_/1Rp-YG9aoP4C?hl=en&gbpv=1',
            'purchase_link': 'https://www.amazon.com/s?k=Feel+the+Fear+and+Do+It+Anyway'
        },
        {
            'title': 'Daring Greatly',
            'authors': ['Brené Brown'],
            'page_count': 320,
            'description': 'How the courage to be vulnerable transforms the way we live, love, parent, and lead.',
            'thumbnail': 'https://m.media-amazon.com/images/I/81I-u0X86XL._AC_UF1000,1000_QL80_.jpg',
            'preview_link': 'https://www.google.com/books/edition/_/6X8WAwAAQBAJ?hl=en&gbpv=1',
            'purchase_link': 'https://www.amazon.com/Daring-Greatly-Courage-Vulnerable-Transforms/dp/1592408419'
        },
        {
            'title': 'The Art of War (Free Ebook)',
            'authors': ['Sun Tzu'],
            'page_count': 100,
            'description': 'Classic strategy on overcoming fear and managing conflict.',
            'thumbnail': 'https://m.media-amazon.com/images/I/51p6y-f+K5L._SY445_SX342_.jpg',
            'preview_link': 'https://www.gutenberg.org/ebooks/132',
            'purchase_link': 'https://www.gutenberg.org/ebooks/132'
        },
        {
            'title': 'Man\'s Search for Meaning',
            'authors': ['Viktor Frankl'],
            'page_count': 165,
            'description': 'A psychologist\'s memoir of survival in concentration camps and his theory of logotherapy.',
            'thumbnail': 'https://m.media-amazon.com/images/I/81I-u0X86XL._AC_UF1000,1000_QL80_.jpg',
            'preview_link': 'https://www.google.com/books/edition/_/zF8WAwAAQBAJ?hl=en',
            'purchase_link': 'https://www.amazon.com/Mans-Search-Meaning-Viktor-Frankl/dp/080701429X'
        },
        {
            'title': 'The Gift of Fear',
            'authors': ['Gavin de Becker'],
            'page_count': 416,
            'description': 'Survival signals that protect us from violence.',
            'thumbnail': 'https://m.media-amazon.com/images/I/41-rR5X60-L._SY445_SX342_.jpg',
            'preview_link': 'https://www.google.com/books/edition/_/7X8WAwAAQBAJ?hl=en',
            'purchase_link': 'https://www.amazon.com/Gift-Fear-Survival-Signals-Violence/dp/0440226198'
        }
    ],
    'Neutral': [
        {
            'title': 'The Power of Now',
            'authors': ['Eckhart Tolle'],
            'page_count': 236,
            'description': 'A guide to spiritual enlightenment through living in the present moment.',
            'thumbnail': 'https://m.media-amazon.com/images/I/41m9v6+m+XL._SY445_SX342_.jpg',
            'preview_link': 'https://www.google.com/books/edition/_/MeY8EAAAQBAJ?hl=en',
            'purchase_link': 'https://www.amazon.com/Power-Now-Guide-Spiritual-Enlightenment/dp/1577314808'
        },
        {
            'title': 'Atomic Habits',
            'authors': ['James Clear'],
            'page_count': 320,
            'description': 'An easy & proven way to build good habits & break bad ones.',
            'thumbnail': 'https://m.media-amazon.com/images/I/81I-u0X86XL._AC_UF1000,1000_QL80_.jpg',
            'preview_link': 'https://www.google.com/books/edition/_/6X8WAwAAQBAJ?hl=en&gbpv=1',
            'purchase_link': 'https://www.jamesclear.com/atomic-habits'
        },
        {
            'title': 'The Alchemist',
            'authors': ['Paulo Coelho'],
            'page_count': 208,
            'description': 'A mystical story about following your dreams and listening to your heart.',
            'thumbnail': 'https://m.media-amazon.com/images/I/71+v9V7B+5L._AC_UF1000,1000_QL80_.jpg',
            'preview_link': 'https://www.google.com/books/edition/_/f-Y8EAAAQBAJ?hl=en',
            'purchase_link': 'https://www.amazon.com/Alchemist-Paulo-Coelho/dp/0062315005'
        },
        {
            'title': 'Sapiens: A Brief History of Humankind',
            'authors': ['Yuval Noah Harari'],
            'page_count': 443,
            'description': 'Exploring the history of our species from the dawn of time to the present.',
            'thumbnail': 'https://m.media-amazon.com/images/I/418Cg1lU4YL._SY445_SX342_.jpg',
            'preview_link': 'https://www.google.com/books/edition/_/6X8WAwAAQBAJ?hl=en',
            'purchase_link': 'https://www.amazon.com/Sapiens-Humankind-Yuval-Noah-Harari/dp/0062316095'
        },
        {
            'title': 'The 7 Habits of Highly Effective People',
            'authors': ['Stephen Covey'],
            'page_count': 381,
            'description': 'A principle-centered approach for solving personal and professional problems.',
            'thumbnail': 'https://m.media-amazon.com/images/I/719S98m6S6L._AC_UF1000,1000_QL80_.jpg',
            'preview_link': 'https://www.google.com/books/edition/_/7X8WAwAAQBAJ?hl=en',
            'purchase_link': 'https://www.amazon.com/Habits-Highly-Effective-People-Powerful/dp/0743272455'
        }
    ]
}

def get_gutenberg_books(emotion):
    """Fetch 100% free full-text books from Project Gutenberg via GutenDex."""
    mapping = {
        'Happy': 'joy',
        'Sad': 'resilience',
        'Angry': 'peace',
        'Surprised': 'wonder',
        'Fear': 'courage',
        'Neutral': 'wisdom'
    }
    query = mapping.get(emotion, 'inspiration')
    url = f"https://gutendex.com/books/?search={query}&languages=en"
    
    try:
        response = requests.get(url, timeout=7)
        if response.status_code == 200:
            results = response.json().get('results', [])
            books = []
            for item in results[:3]:
                # Gutenberg books are always free and full-text
                title = item.get('title', 'Classic Work')
                authors = [a.get('name', 'Classic Author') for a in item.get('authors', [])]
                
                # Gutenberg formats often include a direct 'text/html' link for reading
                formats = item.get('formats', {})
                read_link = formats.get('text/html') or formats.get('application/epub+zip') or f"https://www.gutenberg.org/ebooks/{item.get('id')}"
                
                books.append({
                    'title': f"{title} (Free Classic)",
                    'authors': authors,
                    'page_count': 'Full Book',
                    'description': f"A 100% free, full-text classic on {query} from Project Gutenberg.",
                    'thumbnail': formats.get('image/jpeg', 'https://via.placeholder.com/128x192?text=Gutenberg'),
                    'preview_link': read_link,
                    'purchase_link': read_link # It's free!
                })
            return books
    except:
        return []
    return []

def get_dbooks_books(emotion):
    """Fetch modern free books from DBooks API."""
    mapping = {
        'Happy': 'inspiration',
        'Sad': 'comforting+stories',
        'Angry': 'peace',
        'Surprised': 'discovery',
        'Fear': 'courage',
        'Neutral': 'philosophy'
    }
    query = mapping.get(emotion, 'inspiration')
    url = f"https://www.dbooks.org/api/search/{query}"
    
    try:
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            data = response.json()
            if data.get('status') == 'ok':
                results = data.get('books', [])
                books = []
                for item in results[:3]:
                    books.append({
                        'title': f"{item.get('title')} (DBooks)",
                        'authors': [item.get('authors', 'Modern Author')],
                        'page_count': 'Full Read',
                        'description': item.get('subtitle') or f"A modern free-to-read book on {query}.",
                        'thumbnail': item.get('image', 'https://via.placeholder.com/128x192?text=DBooks'),
                        'preview_link': item.get('url'),
                        'purchase_link': item.get('url')
                    })
                return books
    except:
        return []
    return []

def get_open_library_books(emotion):
    """Fetch free-to-read books from Open Library."""
    mapping = {
        'Happy': 'happiness',
        'Sad': 'healing',
        'Angry': 'calm',
        'Surprised': 'adventure',
        'Fear': 'bravery',
        'Neutral': 'meditation'
    }
    query = mapping.get(emotion, 'inspiration')
    url = f"https://openlibrary.org/search.json?q={query}&limit=3&languages=eng"
    
    try:
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            docs = response.json().get('docs', [])
            books = []
            for doc in docs[:3]:
                title = doc.get('title', 'Unknown Title')
                authors = doc.get('author_name', ['Unknown Author'])
                cover_id = doc.get('cover_i')
                key = doc.get('key', '')
                
                books.append({
                    'title': f"{title} (Free Read)",
                    'authors': authors,
                    'page_count': doc.get('number_of_pages_median', 'N/A'),
                    'description': f"A free-to-read archived book from the Open Library collection.",
                    'thumbnail': f"https://covers.openlibrary.org/b/id/{cover_id}-M.jpg" if cover_id else 'https://via.placeholder.com/128x192?text=Open+Library',
                    'preview_link': f"https://openlibrary.org{key}",
                    'purchase_link': f"https://openlibrary.org{key}"
                })
            return books
    except:
        return []
    return []

def get_book_recommendations(emotion):
    # Check cache first for instant response
    cache_key = f"book_recs_{emotion}"
    cached_recs = cache.get(cache_key)
    if cached_recs:
        return cached_recs

    recommendations = []
    
    # Use ThreadPoolExecutor to fetch from all 3 sources in parallel (MUCH FASTER)
    with ThreadPoolExecutor(max_workers=3) as executor:
        # Submit all tasks
        future_dbooks = executor.submit(get_dbooks_books, emotion)
        future_gutenberg = executor.submit(get_gutenberg_books, emotion)
        future_openlib = executor.submit(get_open_library_books, emotion)
        
        # Collect results as they come in
        try:
            recommendations.extend(future_dbooks.result())
            recommendations.extend(future_gutenberg.result())
            recommendations.extend(future_openlib.result())
        except Exception as e:
            print(f"Error fetching recommendations: {e}")

    # Final Fallback if APIs fail or are slow
    if not recommendations:
        final_recs = FALLBACK_BOOKS.get(emotion, [])
    else:
        final_recs = recommendations[:6]
        
    # Store in cache for 1 hour
    cache.set(cache_key, final_recs, 3600)
    return final_recs

def home(request):
    if request.user.is_authenticated:
        return redirect('dashboard')
    return render(request, 'core/home.html')

@login_required
def dashboard(request):
    entries = MoodEntry.objects.filter(user=request.user).order_by('-created_at')
    
    # Analytics data for the last 7 days
    seven_days_ago = timezone.now() - timedelta(days=7)
    stats = MoodEntry.objects.filter(user=request.user, created_at__gte=seven_days_ago) \
                             .values('emotion') \
                             .annotate(count=Count('emotion')) \
                             .order_by('-count')
    
    labels = [s['emotion'] for s in stats]
    data = [s['count'] for s in stats]
    
    # Trend data (Entries per day for last 7 days)
    trend_values = []
    trend_labels = []
    for i in range(6, -1, -1):
        day = timezone.now().date() - timedelta(days=i)
        count = MoodEntry.objects.filter(user=request.user, created_at__date=day).count()
        trend_labels.append(day.strftime('%b %d'))
        trend_values.append(count)

    context = {
        'entries': entries,
        'labels': json.dumps(labels),
        'data': json.dumps(data),
        'trend_labels': json.dumps(trend_labels),
        'trend_data': json.dumps(trend_values),
        'latest_entry': entries.first() if entries.exists() else None
    }
    return render(request, 'core/dashboard.html', context)

@login_required
def record_mood(request):
    return render(request, 'core/record_mood.html')

@login_required
def entry_detail(request, pk):
    entry = get_object_or_404(MoodEntry, pk=pk, user=request.user)
    return render(request, 'core/entry_detail.html', {'entry': entry})

@login_required
def timeline(request):
    entries = MoodEntry.objects.filter(user=request.user).order_by('-created_at')
    return render(request, 'core/timeline.html', {'entries': entries})

@login_required
@csrf_exempt
def process_facial_expression(request):
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            image_data = data.get('image')
            
            # Remove header if present
            if 'base64,' in image_data:
                header, image_data = image_data.split('base64,')
            
            # Decode image
            img_bytes = base64.b64decode(image_data)
            nparr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            # --- Emotion Detection Logic ---
            emotions = ['Happy', 'Sad', 'Angry', 'Surprised', 'Fear', 'Neutral']
            
            # --- Improved Face Detection ---
            # Using slightly more conservative parameters to reduce false positives
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(30, 30))
            
            if len(faces) == 0:
                # If no primary face, try a more relaxed search
                faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(20, 20))
                if len(faces) == 0:
                    return JsonResponse({'status': 'error', 'message': 'No face detected. Please ensure you are in a well-lit area.'})
            
            # --- Improved AI Emotion Detection ---
            if EMOTION_NET is not None:
                try:
                    # Get the most 'central' face or largest
                    gray_h, gray_w = gray.shape
                    center_y, center_x = gray_h // 2, gray_w // 2
                    
                    def dist_to_center(f):
                        fx, fy, fw, fh = f
                        return ((fx + fw/2) - center_x)**2 + ((fy + fh/2) - center_y)**2
                    
                    target_face = min(faces, key=dist_to_center)
                    (x, y, w, h) = target_face
                    
                    # More generous padding for better expression context
                    padding_w = int(w * 0.15)
                    padding_h = int(h * 0.15)
                    y1, y2 = max(0, y - padding_h), min(gray.shape[0], y + h + padding_h)
                    x1, x2 = max(0, x - padding_w), min(gray.shape[1], x + w + padding_w)
                    
                    roi_gray = gray[y1:y2, x1:x2]
                    
                    # --- Advanced Preprocessing ---
                    # 1. Contrast Stretching + CLAHE
                    roi_gray = cv2.normalize(roi_gray, None, 0, 255, cv2.NORM_MINMAX)
                    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
                    roi_gray = clahe.apply(roi_gray)
                    
                    # 2. Resizing with better interpolation
                    roi_gray = cv2.resize(roi_gray, (64, 64), interpolation=cv2.INTER_CUBIC)
                    
                    # 3. Model Inference
                    blob = cv2.dnn.blobFromImage(roi_gray, 1.0, (64, 64), (0,))
                    EMOTION_NET.setInput(blob)
                    output = EMOTION_NET.forward()
                    
                    # Apply Softmax to get probabilities (confidence)
                    exp_scores = np.exp(output[0] - np.max(output[0]))
                    probs = exp_scores / exp_scores.sum()
                    confidence = np.max(probs)
                    
                    # Map result
                    label_map = {
                        0: 'Neutral', 1: 'Happy', 2: 'Surprised', 3: 'Sad', 
                        4: 'Angry', 5: 'Angry', 6: 'Fear', 7: 'Neutral'
                    }
                    
                    raw_index = np.argmax(output[0])
                    # Only accept if confidence is reasonable, otherwise fallback to Neutral
                    if confidence > 0.35:
                        selected_emotion = label_map.get(raw_index, 'Neutral')
                    else:
                        selected_emotion = 'Neutral'
                        
                except Exception as detect_error:
                    print(f"Inference error: {detect_error}")
                    selected_emotion = 'Neutral'
            else:
                selected_emotion = 'Neutral'
            
            # Generate diary entry and suggestion
            mood_data = DIARY_TEMPLATES.get(selected_emotion)
            diary_text = random.choice(mood_data['entries'])
            inspirational_quote = get_inspirational_quote(selected_emotion)
            recommended_music_list = get_music_recommendations(selected_emotion)
            recommended_music = random.choice(recommended_music_list)
            recommended_books = get_book_recommendations(selected_emotion)
            
            from django.core.files.base import ContentFile
            # Save entry
            entry = MoodEntry.objects.create(
                user=request.user,
                emotion=selected_emotion,
                mood_type='FACIAL',
                diary_text=diary_text,
                suggestion=inspirational_quote, # Using dynamic quote as suggestion
                recommended_music=recommended_music,
                recommended_books=recommended_books
            )
            # Save the captured image frame
            entry.expression_image.save(f'expression_{entry.id}.jpg', ContentFile(img_bytes), save=True)
            
            return JsonResponse({
                'status': 'success',
                'emotion': selected_emotion,
                'diary_text': diary_text,
                'suggestion': inspirational_quote,
                'recommended_music': recommended_music,
                'recommended_books': recommended_books,
                'entry_id': entry.id
            })
            
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)})
            
    return JsonResponse({'status': 'error', 'message': 'Invalid request'})

@login_required
@csrf_exempt
def save_emoji_mood(request):
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            emotion = data.get('emotion')
            
            if emotion not in DIARY_TEMPLATES:
                return JsonResponse({'status': 'error', 'message': 'Invalid emotion'})
            
            mood_data = DIARY_TEMPLATES.get(emotion)
            diary_text = random.choice(mood_data['entries'])
            suggestion = random.choice(mood_data['suggestions'])
            recommended_music_list = get_music_recommendations(emotion)
            recommended_music = random.choice(recommended_music_list)
            recommended_books = get_book_recommendations(emotion)
            inspirational_quote = get_inspirational_quote(emotion)
            
            entry = MoodEntry.objects.create(
                user=request.user,
                emotion=emotion,
                mood_type='EMOJI',
                diary_text=diary_text,
                suggestion=inspirational_quote,
                recommended_music=recommended_music,
                recommended_books=recommended_books
            )
            
            return JsonResponse({
                'status': 'success',
                'emotion': emotion,
                'diary_text': diary_text,
                'suggestion': inspirational_quote,
                'recommended_music': recommended_music,
                'recommended_books': recommended_books,
                'entry_id': entry.id
            })
        except Exception as e:
            return JsonResponse({'status': 'error', 'message': str(e)})
            
    return JsonResponse({'status': 'error', 'message': 'Invalid request'})
            
@login_required
@csrf_exempt
def live_detect_emotion(request):
    """Lightweight endpoint for real-time visual feedback."""
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            image_data = data.get('image', '').split(',')[1]
            img_bytes = base64.b64decode(image_data)
            nparr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = FACE_CASCADE.detectMultiScale(gray, 1.1, 5)
            
            if len(faces) == 0 or EMOTION_NET is None:
                return JsonResponse({'status': 'none'})
                
            largest_face = max(faces, key=lambda f: f[2] * f[3])
            (x, y, w, h) = largest_face
            roi_gray = gray[y:y+h, x:x+w]
            roi_gray = cv2.resize(roi_gray, (64, 64), interpolation=cv2.INTER_AREA)
            
            blob = cv2.dnn.blobFromImage(roi_gray, 1.0, (64, 64), (0,))
            EMOTION_NET.setInput(blob)
            output = EMOTION_NET.forward()
            
            label_map = {
                0: 'Neutral', 1: 'Happy', 2: 'Surprised', 3: 'Sad', 
                4: 'Angry', 5: 'Angry', 6: 'Fear', 7: 'Neutral'
            }
            emotion = label_map.get(np.argmax(output[0]), 'Neutral')
            return JsonResponse({'status': 'success', 'emotion': emotion})
        except:
            return JsonResponse({'status': 'error'})
    return JsonResponse({'status': 'error'})

@login_required
def export_csv(request):
    import csv
    from django.http import HttpResponse

    response = HttpResponse(content_type='text/csv')
    response['Content-Disposition'] = f'attachment; filename="mood_diary_export_{timezone.now().strftime("%Y%m%d")}.csv"'
    
    writer = csv.writer(response)
    writer.writerow(['Date', 'Emotion', 'Type', 'Diary Text', 'Suggestion'])
    
    entries = MoodEntry.objects.filter(user=request.user).order_by('-created_at')
    for entry in entries:
        writer.writerow([
            entry.created_at.strftime('%Y-%m-%d %H:%M'),
            entry.emotion,
            entry.get_mood_type_display(),
            entry.diary_text,
            entry.suggestion or ''
        ])
    
    return response

@login_required
def export_json(request):
    from django.http import JsonResponse
    
    entries = MoodEntry.objects.filter(user=request.user).order_by('-created_at')
    data = []
    for entry in entries:
        data.append({
            'date': entry.created_at.isoformat(),
            'emotion': entry.emotion,
            'type': entry.get_mood_type_display(),
            'diary_text': entry.diary_text,
            'suggestion': entry.suggestion or ''
        })
    
    return JsonResponse(data, safe=False, json_dumps_params={'indent': 2})
