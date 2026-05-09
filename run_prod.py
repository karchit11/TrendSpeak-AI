import os
from waitress import serve
from app import app
from config import HOST, PORT

if __name__ == '__main__':
    print("=" * 60)
    print("  >> AI CryptoTrader -- Production Mode")
    print("=" * 60)
    print(f"  Waitress server starting at http://{HOST}:{PORT}")
    print("  Press Ctrl+C to stop.\n")

    # In a real production deployment, consider binding to 0.0.0.0
    # instead of just localhost, based on your networking setup.
    serve(app, host=HOST, port=PORT)
