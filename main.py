"""
Main entry point for AI CryptoTrader.
Run: python main.py
"""
import webbrowser
import threading
import time

from app import app
from config import HOST, PORT, DEBUG


def open_browser():
    """Open the browser a moment after the server starts."""
    time.sleep(1.5)
    webbrowser.open(f"http://127.0.0.1:{PORT}")


if __name__ == '__main__':
    print("=" * 60)
    print("  >> AI CryptoTrader -- Ensemble Trading Bot")
    print("=" * 60)
    print(f"  Server starting at http://127.0.0.1:{PORT}")
    print("  Press Ctrl+C to stop.\n")

    # Open browser automatically
    t = threading.Thread(target=open_browser, daemon=True)
    t.start()

    app.run(host=HOST, port=PORT, debug=DEBUG, use_reloader=False)
