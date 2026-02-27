"""
Flask web server for TrendSpeak AI.
Serves the dashboard and exposes REST API endpoints.
"""
import json
import os
import time
from functools import lru_cache
from flask import Flask, jsonify, render_template, request, session, redirect, url_for, flash
from werkzeug.security import generate_password_hash, check_password_hash

from dotenv import load_dotenv

from config import SYMBOLS, DEFAULT_SYMBOL, DEFAULT_PERIOD, DEFAULT_INTERVAL, HOST, PORT, DEBUG, CACHE_TTL
from src.utils.data_processing import fetch_data, compute_features
from src.utils.trading_bot import EnsembleTrader
from src.utils.visualization import get_chart_data, get_performance_stats
from src.utils.llm_explainer import generate_explanation
from src.utils.sentiment_analyzer import get_sentiment
from src.utils.chatbot import chat as chatbot_chat, get_welcome_message

load_dotenv()

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'trendspeak-dev-secret-key-2024')

# ------------------------------------------------------------------ #
# Simple in-memory user store                                          #
# { username: hashed_password }                                        #
# ------------------------------------------------------------------ #
_users: dict = {}

# ------------------------------------------------------------------ #
# Simple TTL cache (symbol -> (result, timestamp))                    #
# ------------------------------------------------------------------ #
_cache: dict = {}


def get_cached_or_fetch(symbol: str, period: str = DEFAULT_PERIOD, interval: str = DEFAULT_INTERVAL) -> dict:
    """Fetch data & compute signals, with a TTL-based cache."""
    cache_key = f"{symbol}_{period}_{interval}"
    now = time.time()

    if cache_key in _cache:
        result, ts = _cache[cache_key]
        if now - ts < CACHE_TTL:
            return result

    # Fetch & process
    df = fetch_data(symbol, period=period, interval=interval)

    trader = EnsembleTrader()
    trader.train(df)
    signal_data = trader.get_signal(df)

    chart_data = get_chart_data(df)
    stats = get_performance_stats(df)

    result = {
        'symbol': symbol,
        'signal': signal_data['signal'],
        'confidence': signal_data['confidence'],
        'breakdown': signal_data['breakdown'],
        'rsi': signal_data['rsi_value'],
        'macd': signal_data['macd_value'],
        'price': signal_data['price'],
        'price_change_pct': signal_data['price_change_pct'],
        'stats': stats,
        'chart': chart_data,
    }

    # Add Sentiment Analysis
    try:
        sentiment = get_sentiment(symbol)
    except Exception:
        sentiment = {'compound': 0.0, 'label': 'Neutral', 'count': 0, 'headlines': []}
    result['sentiment'] = sentiment

    # Add TrendSpeak AI Explanation (now includes sentiment context)
    llm_output = generate_explanation({**result, 'sentiment': sentiment})
    result['explanation'] = llm_output.get('explanation')
    result['risk_rating'] = llm_output.get('risk_rating')

    _cache[cache_key] = (result, now)
    return result


# ------------------------------------------------------------------ #
# Routes                                                               #
# ------------------------------------------------------------------ #

@app.route('/')
def index():
    """Serve the main dashboard (requires login)."""
    if 'username' not in session:
        return redirect(url_for('login'))
    return render_template('index.html', symbols=SYMBOLS, default_symbol=DEFAULT_SYMBOL,
                           username=session['username'])


@app.route('/login', methods=['GET', 'POST'])
def login():
    """Login page."""
    if 'username' in session:
        return redirect(url_for('index'))
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        user_hash = _users.get(username)
        if not user_hash or not check_password_hash(user_hash, password):
            flash('Invalid username or password.', 'error')
            return render_template('login.html', active_tab='signin')
        session['username'] = username
        return redirect(url_for('index'))
    return render_template('login.html', active_tab='signin')


@app.route('/signup', methods=['GET', 'POST'])
def signup():
    """Sign-up page."""
    if 'username' in session:
        return redirect(url_for('index'))
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        confirm  = request.form.get('confirm', '')
        if len(username) < 3:
            flash('Username must be at least 3 characters.', 'error')
            return render_template('login.html', active_tab='signup')
        if len(password) < 6:
            flash('Password must be at least 6 characters.', 'error')
            return render_template('login.html', active_tab='signup')
        if password != confirm:
            flash('Passwords do not match.', 'error')
            return render_template('login.html', active_tab='signup')
        if username in _users:
            flash(f'Username "{username}" is already taken.', 'error')
            return render_template('login.html', active_tab='signup')
        _users[username] = generate_password_hash(password)
        session['username'] = username
        flash(f'Welcome, {username}! Your account has been created.', 'success')
        return redirect(url_for('index'))
    return render_template('login.html', active_tab='signup')


@app.route('/logout')
def logout():
    """Log out and redirect to login page."""
    session.pop('username', None)
    flash('You have been signed out.', 'success')
    return redirect(url_for('login'))


@app.route('/api/signal')
def api_signal():
    """
    GET /api/signal?symbol=BTC-USD&period=6mo&interval=1d
    Returns ensemble signal + chart data for the requested symbol.
    """
    symbol = request.args.get('symbol', DEFAULT_SYMBOL).upper()
    period = request.args.get('period', DEFAULT_PERIOD)
    interval = request.args.get('interval', DEFAULT_INTERVAL)

    if symbol not in SYMBOLS:
        return jsonify({'error': f"Unsupported symbol '{symbol}'. Allowed: {SYMBOLS}"}), 400

    try:
        data = get_cached_or_fetch(symbol, period=period, interval=interval)
        return jsonify(data)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/symbols')
def api_symbols():
    """GET /api/symbols — Returns list of supported symbols."""
    return jsonify({'symbols': SYMBOLS})


@app.route('/api/welcome')
def api_welcome():
    """
    GET /api/welcome?symbol=BTC-USD
    Returns the chatbot welcome message using cached market data.
    """
    symbol = request.args.get('symbol', DEFAULT_SYMBOL).upper()
    try:
        data = get_cached_or_fetch(symbol)
        return jsonify({'message': get_welcome_message(data)})
    except Exception:
        return jsonify({'message': (
            "👋 Hi! I'm TrendSpeak, your AI analysis assistant. "
            "Ask me anything about the current signals!\n\n"
            "\u26a0\ufe0f Educational only. Not financial advice."
        )})


@app.route('/api/chat', methods=['POST'])
def api_chat():
    """
    POST /api/chat
    Body: { "message": str, "symbol": str, "history": [{role, text}] }
    Returns: { "reply": str }
    """
    body = request.get_json(force=True, silent=True) or {}
    user_message = (body.get('message') or '').strip()
    symbol = (body.get('symbol') or DEFAULT_SYMBOL).upper()
    history = body.get('history') or []

    if not user_message:
        return jsonify({'error': 'No message provided.'}), 400

    if symbol not in SYMBOLS:
        symbol = DEFAULT_SYMBOL

    try:
        market_data = get_cached_or_fetch(symbol)
        reply = chatbot_chat(user_message, market_data, history)
        return jsonify({'reply': reply})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(host=HOST, port=PORT, debug=DEBUG)
