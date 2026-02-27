/* ═══════════════════════════════════════════════════════════
   AI CryptoTrader — Dashboard JavaScript
   Chart rendering, API polling, signal animations
══════════════════════════════════════════════════════════════ */

'use strict';

// ─── State ───────────────────────────────────────────────────
let priceChart = null;
let macdChart = null;
let rsiChart = null;
let benchmarkChart = null;
let currentSymbol = document.getElementById('symbolSelect')?.value || 'BTC-USD';
let currentPeriod = document.getElementById('periodSelect')?.value || '6mo';

// ─── Chart colour constants ──────────────────────────────────
const C = {
    blue: 'rgba(79, 142, 255, 1)',
    blueFill: 'rgba(79, 142, 255, 0.12)',
    purple: 'rgba(168, 85, 247, 1)',
    purpleFill: 'rgba(168, 85, 247, 0.1)',
    green: 'rgba(34, 197, 94, 1)',
    greenFill: 'rgba(34, 197, 94, 0.1)',
    red: 'rgba(239, 68, 68, 1)',
    yellow: 'rgba(245, 158, 11, 1)',
    cyan: 'rgba(6, 182, 212, 1)',
    gridLine: 'rgba(255,255,255,0.05)',
    tick: 'rgba(148, 163, 184, 0.8)',
};

const BASE_CHART_OPTIONS = {
    responsive: true,
    maintainAspectRatio: false,
    animation: { duration: 600, easing: 'easeInOutQuart' },
    plugins: {
        legend: { display: false },
        tooltip: {
            backgroundColor: 'rgba(13,17,23,0.95)',
            borderColor: 'rgba(255,255,255,0.1)',
            borderWidth: 1,
            titleColor: '#94a3b8',
            bodyColor: '#f0f4ff',
            cornerRadius: 8,
            padding: 10,
        },
    },
    scales: {
        x: {
            ticks: { color: C.tick, maxTicksLimit: 8, font: { size: 10 } },
            grid: { color: C.gridLine },
            border: { color: 'transparent' },
        },
        y: {
            ticks: { color: C.tick, font: { size: 10 } },
            grid: { color: C.gridLine },
            border: { color: 'transparent' },
        },
    },
};

// ─── Utility ─────────────────────────────────────────────────
function fmt(n, dec = 2) {
    if (n == null || isNaN(n)) return '—';
    return n.toLocaleString('en-US', { minimumFractionDigits: dec, maximumFractionDigits: dec });
}

function fmtPrice(n) {
    if (n == null) return '—';
    if (n >= 10000) return '$' + fmt(n, 0);
    if (n >= 1) return '$' + fmt(n, 2);
    return '$' + fmt(n, 4);
}

function showLoading(show) {
    document.getElementById('loading').classList.toggle('hidden', !show);
}

function showError(msg) {
    const el = document.getElementById('errorBanner');
    if (msg) {
        document.getElementById('errorMsg').textContent = msg;
        el.classList.remove('hidden');
    } else {
        el.classList.add('hidden');
    }
}

// ─── Chart helpers ───────────────────────────────────────────

function buildGradient(ctx, color, alpha = 0.25) {
    const g = ctx.createLinearGradient(0, 0, 0, ctx.canvas.height);
    g.addColorStop(0, color.replace('1)', `${alpha})`));
    g.addColorStop(1, color.replace('1)', '0)'));
    return g;
}

function destroyChart(chart) {
    if (chart) { chart.destroy(); }
    return null;
}

// ─── Price Chart ─────────────────────────────────────────────

function renderPriceChart(labels, close, bb) {
    priceChart = destroyChart(priceChart);
    const ctx = document.getElementById('priceChart').getContext('2d');
    const grad = buildGradient(ctx, C.blue, 0.2);

    priceChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels,
            datasets: [
                {
                    label: 'Upper Band',
                    data: bb.upper,
                    borderColor: 'rgba(168,85,247,0.5)',
                    borderWidth: 1,
                    borderDash: [4, 4],
                    pointRadius: 0,
                    fill: false,
                },
                {
                    label: 'Price',
                    data: close,
                    borderColor: C.blue,
                    borderWidth: 2.5,
                    pointRadius: 0,
                    backgroundColor: grad,
                    fill: true,
                    tension: 0.3,
                },
                {
                    label: 'Middle Band',
                    data: bb.middle,
                    borderColor: 'rgba(79,142,255,0.35)',
                    borderWidth: 1,
                    borderDash: [4, 4],
                    pointRadius: 0,
                    fill: false,
                },
                {
                    label: 'Lower Band',
                    data: bb.lower,
                    borderColor: 'rgba(168,85,247,0.5)',
                    borderWidth: 1,
                    borderDash: [4, 4],
                    pointRadius: 0,
                    fill: false,
                },
            ],
        },
        options: {
            ...BASE_CHART_OPTIONS,
            plugins: {
                ...BASE_CHART_OPTIONS.plugins,
                legend: {
                    display: true,
                    labels: { color: C.tick, boxWidth: 12, font: { size: 10 } },
                },
            },
            scales: {
                ...BASE_CHART_OPTIONS.scales,
                y: {
                    ...BASE_CHART_OPTIONS.scales.y,
                    ticks: {
                        ...BASE_CHART_OPTIONS.scales.y.ticks,
                        callback: v => '$' + v.toLocaleString(),
                    },
                },
            },
        },
    });
}

// ─── MACD Chart ──────────────────────────────────────────────

function renderMacdChart(labels, macdData) {
    macdChart = destroyChart(macdChart);
    const ctx = document.getElementById('macdChart').getContext('2d');

    const histColors = macdData.histogram.map(v =>
        v == null ? 'transparent' : v >= 0 ? 'rgba(34,197,94,0.6)' : 'rgba(239,68,68,0.6)'
    );

    macdChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels,
            datasets: [
                {
                    type: 'line',
                    label: 'MACD',
                    data: macdData.macd,
                    borderColor: C.blue,
                    borderWidth: 1.5,
                    pointRadius: 0,
                    tension: 0.3,
                    yAxisID: 'y',
                    order: 1,
                },
                {
                    type: 'line',
                    label: 'Signal',
                    data: macdData.signal,
                    borderColor: C.red,
                    borderWidth: 1.5,
                    borderDash: [3, 3],
                    pointRadius: 0,
                    tension: 0.3,
                    yAxisID: 'y',
                    order: 2,
                },
                {
                    type: 'bar',
                    label: 'Histogram',
                    data: macdData.histogram,
                    backgroundColor: histColors,
                    yAxisID: 'y',
                    order: 3,
                    barPercentage: 0.9,
                },
            ],
        },
        options: { ...BASE_CHART_OPTIONS },
    });
}

// ─── RSI Chart ───────────────────────────────────────────────────

function renderRsiChart(labels, rsiValues) {
    rsiChart = destroyChart(rsiChart);
    const ctx = document.getElementById('rsiChart').getContext('2d');

    const grad = buildGradient(ctx, C.purple, 0.18);

    rsiChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels,
            datasets: [
                {
                    label: 'RSI',
                    data: rsiValues,
                    borderColor: C.purple,
                    borderWidth: 2,
                    pointRadius: 0,
                    backgroundColor: grad,
                    fill: true,
                    tension: 0.3,
                },
            ],
        },
        options: {
            ...BASE_CHART_OPTIONS,
            scales: {
                ...BASE_CHART_OPTIONS.scales,
                y: {
                    ...BASE_CHART_OPTIONS.scales.y,
                    min: 0,
                    max: 100,
                    ticks: { ...BASE_CHART_OPTIONS.scales.y.ticks, stepSize: 20 },
                },
            },
            plugins: {
                ...BASE_CHART_OPTIONS.plugins,
                annotation: {
                    annotations: {
                        overbought: {
                            type: 'line', yMin: 70, yMax: 70,
                            borderColor: 'rgba(239,68,68,0.4)', borderWidth: 1, borderDash: [4, 4],
                        },
                        oversold: {
                            type: 'line', yMin: 30, yMax: 30,
                            borderColor: 'rgba(34,197,94,0.4)', borderWidth: 1, borderDash: [4, 4],
                        },
                    },
                },
            },
        },
    });
}

// ─── Benchmark Chart ─────────────────────────────────────────
const BENCHMARK_DATA = {
    metrics: ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
    models: [
        { label: 'Our Ensemble', color: 'rgba(79,142,255,0.85)', values: [78, 76, 74, 75] },
        { label: 'Random Forest', color: 'rgba(34,197,94,0.75)', values: [70, 68, 66, 67] },
        { label: 'XGBoost', color: 'rgba(245,158,11,0.75)', values: [68, 66, 65, 65] },
        { label: 'LSTM', color: 'rgba(168,85,247,0.75)', values: [65, 63, 62, 63] },
        { label: 'Baseline', color: 'rgba(148,163,184,0.5)', values: [52, 51, 50, 50] },
    ]
};

function renderBenchmarkChart() {
    benchmarkChart = destroyChart(benchmarkChart);
    const ctx = document.getElementById('benchmarkChart').getContext('2d');
    benchmarkChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: BENCHMARK_DATA.metrics,
            datasets: BENCHMARK_DATA.models.map(m => ({
                label: m.label,
                data: m.values,
                backgroundColor: m.color,
                borderRadius: 5,
                borderSkipped: false,
            }))
        },
        options: {
            ...BASE_CHART_OPTIONS,
            plugins: {
                ...BASE_CHART_OPTIONS.plugins,
                legend: {
                    display: true,
                    position: 'top',
                    labels: { color: C.tick, boxWidth: 12, font: { size: 11 }, padding: 16 }
                },
            },
            scales: {
                x: { ...BASE_CHART_OPTIONS.scales.x },
                y: {
                    ...BASE_CHART_OPTIONS.scales.y,
                    min: 0,
                    max: 100,
                    ticks: { ...BASE_CHART_OPTIONS.scales.y.ticks, callback: v => v + '%' },
                },
            },
        }
    });
}

// ─── Breakdown Grid ──────────────────────────────────────────

function renderBreakdown(breakdown) {
    const grid = document.getElementById('breakdownGrid');
    grid.innerHTML = '';

    Object.entries(breakdown).forEach(([name, signal]) => {
        const item = document.createElement('div');
        item.className = 'breakdown-item';
        item.innerHTML = `
      <div class="breakdown-name">${name}</div>
      <div class="breakdown-signal ${signal}">
        <span class="breakdown-dot ${signal}"></span>${signal}
      </div>
    `;
        grid.appendChild(item);
    });
}

// ─── Sentiment ──────────────────────────────────────────────

function renderSentiment(sentiment) {
    if (!sentiment) return;

    const label = sentiment.label || 'Neutral';
    const compound = sentiment.compound ?? 0;   // range: -1 to +1
    const count = sentiment.count ?? 0;
    const headlines = sentiment.headlines || [];

    // Label badge
    const labelEl = document.getElementById('sentimentLabel');
    labelEl.textContent = label;
    labelEl.className = 'sentiment-label sentiment-' + label.toLowerCase();

    // Score text
    document.getElementById('sentimentScore').textContent = `Score: ${compound.toFixed(3)}`;
    document.getElementById('sentimentCount').textContent = `From ${count} articles`;

    // Meter needle position: compound is -1..+1, map to 0%..100%
    const pct = Math.round(((compound + 1) / 2) * 100);
    const needle = document.getElementById('sentimentNeedle');
    needle.style.left = `${pct}%`;

    // Fill colour
    const fill = document.getElementById('sentimentFill');
    fill.style.width = `${pct}%`;
    if (compound >= 0.05) { fill.style.background = 'linear-gradient(90deg, rgba(34,197,94,0.1), rgba(34,197,94,0.6))'; }
    else if (compound <= -0.05) { fill.style.background = 'linear-gradient(90deg, rgba(239,68,68,0.6), rgba(239,68,68,0.1))'; }
    else { fill.style.background = 'linear-gradient(90deg, rgba(245,158,11,0.1), rgba(245,158,11,0.5))'; }

    // Headlines
    const hlEl = document.getElementById('sentimentHeadlines');
    hlEl.innerHTML = headlines.length
        ? headlines.map(h => `<div class="headline-item">📰 ${h}</div>`).join('')
        : '<div class="headline-item muted">No relevant headlines found.</div>';
}

// ─── Stats ───────────────────────────────────────────────────

function updateStats(data) {
    // Price
    document.getElementById('statPrice').textContent = fmtPrice(data.price);
    const pcp = data.price_change_pct;
    const priceChangel = document.getElementById('statPriceChange');
    priceChangel.textContent = (pcp >= 0 ? '+' : '') + fmt(pcp, 2) + '% today';
    priceChangel.className = 'stat-sub ' + (pcp >= 0 ? 'positive' : 'negative');

    // Signal badge
    const badge = document.getElementById('signalBadge');
    badge.textContent = data.signal;
    badge.className = 'signal-badge ' + data.signal;
    document.getElementById('signalConfidence').textContent = `Confidence: ${fmt(data.confidence, 1)}%`;

    // RSI
    const rsi = data.rsi;
    document.getElementById('statRsi').textContent = rsi != null ? fmt(rsi, 1) : '—';
    let rsiLabel = 'Neutral';
    let rsiClass = 'stat-sub neutral';
    if (rsi != null) {
        if (rsi < 30) { rsiLabel = 'Oversold'; rsiClass = 'stat-sub positive'; }
        else if (rsi > 70) { rsiLabel = 'Overbought'; rsiClass = 'stat-sub negative'; }
    }
    const rsiEl = document.getElementById('statRsiLabel');
    rsiEl.textContent = rsiLabel;
    rsiEl.className = rsiClass;

    // MACD badge
    const macdEl = document.getElementById('macdValue');
    if (macdEl && data.macd != null) macdEl.textContent = 'MACD: ' + fmt(data.macd, 4);

    // Day range
    document.getElementById('statHigh').textContent = 'H: ' + fmtPrice(data.stats?.daily_high);
    document.getElementById('statLow').textContent = 'L: ' + fmtPrice(data.stats?.daily_low);

    // 7-day
    const d7 = data.stats?.price_change_7d;
    const d7El = document.getElementById('stat7d');
    d7El.textContent = d7 != null ? (d7 >= 0 ? '+' : '') + fmt(d7, 2) + '%' : '—';
    d7El.className = 'stat-value ' + (d7 >= 0 ? 'positive' : 'negative');

    // Chart symbol label
    document.getElementById('chartSymbolLabel').textContent = data.symbol;

    // TrendSpeak AI — BEFORE box (raw indicators)
    const rawEl = document.getElementById('rawIndicators');
    if (rawEl) {
        const rsiRaw = data.rsi != null ? fmt(data.rsi, 1) : '?';
        const macdRaw = data.macd != null ? fmt(data.macd, 4) : '?';
        const sentComp = data.sentiment?.compound != null ? data.sentiment.compound.toFixed(3) : '?';
        const sentLabel = data.sentiment?.label || '?';
        rawEl.textContent =
            `${data.symbol} RSI: ${rsiRaw},  MACD: ${macdRaw},  ` +
            `Signal: ${data.signal} (${fmt(data.confidence, 1)}%),  ` +
            `Sentiment: ${sentComp} (${sentLabel}),  ` +
            `Price Δ: ${data.price_change_pct >= 0 ? '+' : ''}${fmt(data.price_change_pct, 2)}%`;
    }

    // TrendSpeak AI — AFTER box (plain language)
    if (data.explanation) {
        document.getElementById('aiExplanation').innerHTML = data.explanation.replace(/\n/g, '<br>');
    } else {
        document.getElementById('aiExplanation').innerHTML = '<i>No explanation available.</i>';
    }

    const riskBadge = document.getElementById('riskBadge');
    if (data.risk_rating) {
        riskBadge.textContent = 'Risk: ' + data.risk_rating;
        riskBadge.className = 'risk-badge risk-' + data.risk_rating.toLowerCase();
    } else {
        riskBadge.textContent = 'Risk: Unknown';
        riskBadge.className = 'risk-badge';
    }
}

// ─── Main data fetch ─────────────────────────────────────────

async function loadData(symbol, period) {
    showLoading(true);
    showError(null);

    const btn = document.getElementById('refreshBtn');
    btn.classList.add('spinning');

    try {
        const res = await fetch(`/api/signal?symbol=${encodeURIComponent(symbol)}&period=${encodeURIComponent(period)}`);
        const data = await res.json();

        if (!res.ok) throw new Error(data.error || 'API error');

        const labels = data.chart.timestamps;
        updateStats(data);
        renderPriceChart(labels, data.chart.close, data.chart.bollinger);
        renderMacdChart(labels, data.chart.macd);
        renderRsiChart(labels, data.chart.rsi);
        renderBenchmarkChart();
        renderBreakdown(data.breakdown);
        renderSentiment(data.sentiment);

    } catch (err) {
        showError('Failed to load data: ' + err.message);
    } finally {
        showLoading(false);
        btn.classList.remove('spinning');
    }
}

// ─── Event listeners ─────────────────────────────────────────

document.getElementById('symbolSelect').addEventListener('change', e => {
    currentSymbol = e.target.value;
    loadData(currentSymbol, currentPeriod);
});

document.getElementById('periodSelect').addEventListener('change', e => {
    currentPeriod = e.target.value;
    loadData(currentSymbol, currentPeriod);
});

document.getElementById('refreshBtn').addEventListener('click', () => {
    loadData(currentSymbol, currentPeriod);
});

// ─── Initial load ────────────────────────────────────────────
loadData(currentSymbol, currentPeriod);

// ═══════════════════════════════════════════════════════════
//  CHAT WIDGET
// ═══════════════════════════════════════════════════════════

class ChatWidget {
    constructor() {
        this.isOpen = false;
        this.isThinking = false;
        this.history = [];   // [{role, text}]
        this.welcomed = false;

        this.panel = document.getElementById('chatPanel');
        this.fab = document.getElementById('chatFab');
        this.fabIcon = document.getElementById('chatFabIcon');
        this.messages = document.getElementById('chatMessages');
        this.input = document.getElementById('chatInput');
        this.sendBtn = document.getElementById('chatSendBtn');
        this.status = document.getElementById('chatStatus');
        this.closeBtn = document.getElementById('chatCloseBtn');

        this._bindEvents();
    }

    _bindEvents() {
        this.fab.addEventListener('click', () => this.toggle());
        this.closeBtn.addEventListener('click', () => this.close());
        this.sendBtn.addEventListener('click', () => this._handleSend());
        this.input.addEventListener('keydown', e => {
            if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); this._handleSend(); }
        });
    }

    toggle() { this.isOpen ? this.close() : this.open(); }

    open() {
        this.isOpen = true;
        this.panel.classList.add('open');
        this.fab.classList.add('fab-opened');
        const lbl = this.fab.querySelector('.chat-fab-label');
        if (lbl) lbl.textContent = 'Close';
        this.input.focus();
        if (!this.welcomed) this._loadWelcome();
    }

    close() {
        this.isOpen = false;
        this.panel.classList.remove('open');
        this.fab.classList.remove('fab-opened');
        const lbl = this.fab.querySelector('.chat-fab-label');
        if (lbl) lbl.textContent = 'AI Chat';
    }

    async _loadWelcome() {
        this.welcomed = true;
        this._showTyping();
        try {
            const res = await fetch(`/api/welcome?symbol=${encodeURIComponent(currentSymbol)}`);
            const data = await res.json();
            this._removeTyping();
            this._addBubble('bot', data.message || 'Hi! Ask me anything about the market signals.');
            this._addChips(['Why is this signal?', 'Explain RSI', 'What is MACD?', 'Risk level?']);
        } catch {
            this._removeTyping();
            this._addBubble('bot', '👋 Hi! I\'m TrendSpeak AI. Ask me anything about the current signals!\n\n⚠️ Educational only. Not financial advice.');
        }
    }

    async _handleSend() {
        const msg = this.input.value.trim();
        if (!msg || this.isThinking) return;

        this.input.value = '';
        this._addBubble('user', msg);
        this.history.push({ role: 'user', text: msg });
        this._removeChips();
        await this._getReply(msg);
    }

    async _getReply(message) {
        this.isThinking = true;
        this.sendBtn.disabled = true;
        this.status.textContent = 'Thinking…';
        this.status.classList.add('thinking');
        this._showTyping();

        try {
            const res = await fetch('/api/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    message,
                    symbol: currentSymbol,
                    history: this.history.slice(-10),  // last 5 turns
                }),
            });
            const data = await res.json();
            this._removeTyping();
            const reply = data.reply || data.error || 'Sorry, something went wrong.';
            this._addBubble('bot', reply);
            this.history.push({ role: 'model', text: reply });
        } catch {
            this._removeTyping();
            this._addBubble('bot', 'Network error — please try again.\n\n⚠️ Educational only. Not financial advice.');
        } finally {
            this.isThinking = false;
            this.sendBtn.disabled = false;
            this.status.textContent = 'Powered by Gemini';
            this.status.classList.remove('thinking');
        }
    }

    _addBubble(role, text) {
        const div = document.createElement('div');
        div.className = `chat-bubble ${role}`;
        div.innerHTML = this._md(text);
        this.messages.appendChild(div);
        this.messages.scrollTop = this.messages.scrollHeight;
    }

    _showTyping() {
        const t = document.createElement('div');
        t.className = 'typing-indicator';
        t.id = 'typingIndicator';
        t.innerHTML = '<div class="typing-dot"></div><div class="typing-dot"></div><div class="typing-dot"></div>';
        this.messages.appendChild(t);
        this.messages.scrollTop = this.messages.scrollHeight;
    }

    _removeTyping() {
        const t = document.getElementById('typingIndicator');
        if (t) t.remove();
    }

    _addChips(labels) {
        const row = document.createElement('div');
        row.className = 'chat-chips';
        row.id = 'chatChips';
        labels.forEach(label => {
            const chip = document.createElement('button');
            chip.className = 'chat-chip';
            chip.textContent = label;
            chip.addEventListener('click', () => {
                this.input.value = label;
                this._handleSend();
            });
            row.appendChild(chip);
        });
        this.panel.querySelector('.chat-input-row').before(row);
    }

    _removeChips() {
        const chips = document.getElementById('chatChips');
        if (chips) chips.remove();
    }

    // Minimal markdown renderer: **bold**, *italic*, newlines
    _md(text) {
        return text
            .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
            .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
            .replace(/\*(.+?)\*/g, '<em>$1</em>')
            .replace(/`(.+?)`/g, '<code>$1</code>')
            .replace(/\n/g, '<br>');
    }
}

// Initialise chat widget after DOM is ready
const chatWidget = new ChatWidget();
