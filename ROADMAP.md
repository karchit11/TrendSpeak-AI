# Project Roadmap

## Phase 1: Core Functionality (Completed)
- [x] Basic Flask Web Server setup.
- [x] Integrate yfinance for live data.
- [x] Develop baseline ensemble models.
- [x] Build web UI dashboard with Chart.js.
- [x] Integrate Gemini API for textual explanations.
- [x] Implement VADER sentiment analysis via RSS.
- [x] Fix missing dependencies in requirements.
- [x] Create test suite.

## Phase 2: Production Readiness (In Progress)
- [ ] Transition from in-memory `_users` dictionary to SQLite/Postgres DB.
- [ ] Use `waitress` or `gunicorn` for a real production deployment.
- [ ] Integrate CI/CD (GitHub Actions) for running PyTest.

## Phase 3: Advanced Capabilities (Planned)
- [ ] Connect directly to Binance API for live execution (auto-trading).
- [ ] Allow users to save their portfolio state.
- [ ] Improve model accuracy through hyperparameter tuning with Azure ML.
