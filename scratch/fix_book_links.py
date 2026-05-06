import os
import django
import json
import sys

# Add current directory to path
sys.path.append(os.getcwd())

# Setup Django environment
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'ai_mood_diary.settings')
django.setup()

from core.models import MoodEntry

def migrate_links():
    entries = MoodEntry.objects.all()
    updated_count = 0
    
    for entry in entries:
        if not entry.recommended_books:
            continue
            
        books = entry.recommended_books
        changed = False
        
        for book in books:
            # Prefer infoLink-style URLs over reader-style URLs
            # Problematic patterns include output=reader, webreader, and some previewLink direct targets
            old_link = book.get('preview_link', '')
            
            if 'output=reader' in old_link or 'webreader' in old_link or 'books.google.com/books?id=' in old_link or 'play.google.com/books/reader' in old_link or 'redir_esc=y' in old_link:
                # If it's a direct book ID link, we try to make it a canonical info page link
                if 'id=' in old_link:
                    # Extract book ID
                    import re
                    match = re.search(r'id=([^&]+)', old_link)
                    if match:
                        book_id = match.group(1)
                        # Canonical info page link
                        new_link = f"https://books.google.com/books/about/?id={book_id}"
                        book['preview_link'] = new_link
                        changed = True
            
            # Ensure all links are https
            if book.get('preview_link') and book['preview_link'].startswith('http://'):
                book['preview_link'] = book['preview_link'].replace('http://', 'https://')
                changed = True
                
        if changed:
            entry.recommended_books = books
            entry.save()
            updated_count += 1
            
    print(f"Successfully updated links in {updated_count} entries to canonical format.")

if __name__ == "__main__":
    migrate_links()
