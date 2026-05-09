# Project State

## Current Status
- **ACTIVE**: Server is currently running at `http://127.0.0.1:5000`.
- Backend API successfully starting.
- Machine Learning logic functional (`test_data_processing`, `test_trading_bot` verified).
- Dependencies fixed (missing items like `feedparser` and `vaderSentiment` added to `requirements.txt`).
- AI endpoints now correctly using `gemini-2.0-flash-exp` (or falling back to mock safely).
- Automated tests passing.
- Production WSGI (`waitress`/`gunicorn`) installed.

## Known Issues
- Currently using an in-memory session `_users` dict for login (wiped on restart). Needs future transition to SQLite/Postgres.

## Next Steps
- Implement robust session management / DB (transition from in-memory to SQLite).
- Set up automated CI/CD for running PyTest on push.
