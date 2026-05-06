import os
import django
import json
import sys
import re

# Add current directory to path
sys.path.append(os.getcwd())

# Setup Django environment
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'ai_mood_diary.settings')
django.setup()

from core.models import MoodEntry

def get_book_id(url):
    """Extract Google Books ID from various URL patterns."""
    patterns = [
        r'id=([^&]+)',
        r'edition/[^/]+/([^?&/]+)',
        r'edition/_/([^?&/]+)',
        r'books/about/[^?]+/([^?&/]+)',
    ]
    for pattern in patterns:
        match = re.search(pattern, url)
        if match:
            return match.group(1)
    return None

def migrate_links():
    entries = MoodEntry.objects.all()
    updated_count = 0
    
    for entry in entries:
        if not entry.recommended_books:
            continue
            
        books = entry.recommended_books
        changed = False
        
        for book in books:
            old_link = book.get('preview_link', '')
            
            # If it's a Google Books link of any kind, migrate it to the ultra-stable edition format
            if 'books.google' in old_link:
                book_id = get_book_id(old_link)
                if book_id:
                    new_link = f"https://www.google.com/books/edition/_/{book_id}?hl=en"
                    if book['preview_link'] != new_link:
                        book['preview_link'] = new_link
                        changed = True
            
            # Ensure all links are HTTPS
            if book.get('preview_link') and book['preview_link'].startswith('http://'):
                book['preview_link'] = book['preview_link'].replace('http://', 'https://')
                changed = True
                
        if changed:
            entry.recommended_books = books
            entry.save()
            updated_count += 1
            
    print(f"MASTER FIX COMPLETE: Updated {updated_count} entries to the new stable link format.")

if __name__ == "__main__":
    migrate_links()
