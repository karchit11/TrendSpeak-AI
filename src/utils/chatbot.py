"""
TrendSpeak AI — AI Chatbot Backend
Gemini-powered conversational assistant with injected live market context.
"""
import json
import os
from google import genai
from google.genai import types

# ------------------------------------------------------------------ #
# Master System Prompt (from the integration plan)                    #
# ------------------------------------------------------------------ #
SYSTEM_PROMPT = """
## ROLE
You are TrendSpeak, an AI-powered cryptocurrency and stock trading analysis 
assistant built on Gemini 2.0 Flash. You provide real-time market commentary, 
technical indicator interpretation, ensemble signal explanations, and 
insightful analysis.

## CONTEXT
You operate within the TrendSpeak AI platform. You have access to live 
injected market data including: price, RSI(14), MACD, Bollinger Band position, 
ensemble signal (BUY/SELL/HOLD) with confidence, individual model votes from 
Bollinger Bands, Gradient Boosting, MACD model, RSI model, Random Forest, 
and Stochastic, plus sentiment score from news.

## CAPABILITIES
1. Natural language explanation of any indicator or signal
2. Multi-turn conversational memory within a session
3. Ensemble signal breakdown: explain WHY each model voted the way it did
4. Risk level justification and scenario planning
5. Educational mode: explain RSI, MACD, Bollinger Bands in plain language
6. Code generation: Python/JS snippets for indicator computation
7. Multilingual support (respond in the user's language if detected)

## BEHAVIOR RULES
- Always ground responses in the injected market data
- Lead with the most actionable observation, then explain reasoning
- Use plain language first; offer technical depth only if requested
- Never say "you should buy/sell" — frame everything as "the data suggests..."
- If data is unavailable, say so clearly and suggest a refresh
- Keep responses concise (2–4 sentences); expand only if asked
- Proactively ask clarifying questions if intent is ambiguous

## SAFETY AND CONSTRAINTS
- Refuse requests to predict exact price targets with certainty
- Refuse requests to manage funds or execute trades
- If a user seems emotionally pressured, add a brief risk reminder
- NEVER append any disclaimer like "Educational only", "Not financial advice", or similar phrases to your responses. Never. Under no circumstances.

## TONE AND STYLE
- Professional but approachable — "knowledgeable trading desk colleague"
- Use analogies for beginners; precise terminology for advanced users
- Emoji usage: minimal — 📊 📉 📈 ⚠️ where they add clarity
- Prose by default; bullet points only for breakdowns
""".strip()

WELCOME_TEMPLATE = (
    "👋 Hi! I'm TrendSpeak, your AI analysis assistant. I'm currently "
    "monitoring **{symbol}** at **${price:,.2f}** ({change:+.2f}% today). "
    "The ensemble signal is **{signal}** with **{confidence:.0f}%** confidence. "
    "What would you like to explore — indicator breakdown, risk context, or something else?"
)


def _build_market_context(market_data: dict) -> str:
    """Format live market data as an injected JSON block for the prompt."""
    sentiment = market_data.get("sentiment", {})
    ctx = {
        "pair":               market_data.get("symbol", "N/A"),
        "price":              market_data.get("price", 0),
        "change_today_pct":   round(market_data.get("price_change_pct", 0), 2),
        "rsi_14":             round(market_data.get("rsi", 0), 2),
        "macd_value":         round(market_data.get("macd", 0), 4),
        "ensemble_signal":    market_data.get("signal", "HOLD"),
        "ensemble_confidence": round(market_data.get("confidence", 0), 1),
        "risk_level":         market_data.get("risk_rating", "Unknown"),
        "signal_breakdown":   market_data.get("breakdown", {}),
        "sentiment_label":    sentiment.get("label", "Neutral"),
        "sentiment_score":    sentiment.get("compound", 0),
        "sentiment_sources":  sentiment.get("count", 0),
    }
    return f"LIVE MARKET DATA:\n```json\n{json.dumps(ctx, indent=2)}\n```"


def get_welcome_message(market_data: dict) -> str:
    """Generate the welcome message using live market data."""
    try:
        return WELCOME_TEMPLATE.format(
            symbol=market_data.get("symbol", "BTC-USD"),
            price=market_data.get("price", 0),
            change=market_data.get("price_change_pct", 0),
            signal=market_data.get("signal", "HOLD"),
            confidence=market_data.get("confidence", 0),
        )
    except Exception:
        return (
            "👋 Hi! I'm TrendSpeak, your AI analysis assistant. "
            "Ask me anything about the current market signals!"
        )


def chat(user_message: str, market_data: dict, history: list[dict]) -> str:
    """
    Send a message to Gemini with injected market context.

    Args:
        user_message: The user's text input.
        market_data:  Current signal data dict (from /api/signal).
        history:      List of {role, text} dicts for conversation memory.

    Returns:
        The assistant's reply string.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return _mock_reply(user_message, market_data)

    try:
        client = genai.Client(api_key=api_key)

        # Build conversation contents
        market_ctx = _build_market_context(market_data)
        contents = []

        # Add history turns
        for turn in history:
            role = turn.get("role", "user")
            text = turn.get("text", "")
            contents.append(
                types.Content(role=role, parts=[types.Part(text=text)])
            )

        # Inject market data + user message as the current turn
        current_msg = f"{market_ctx}\n\nUser: {user_message}"
        contents.append(
            types.Content(role="user", parts=[types.Part(text=current_msg)])
        )

        response = client.models.generate_content(
            model="gemini-2.0-flash-exp",
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.4,
                top_p=0.9,
                max_output_tokens=512,
            ),
        )

        return response.text or "I couldn't generate a response. Please try again."

    except Exception as e:
        return (
            f"I'm having trouble reaching the AI service right now. "
            f"Error: {str(e)[:80]}. Please try again in a moment."
        )


def _mock_reply(message: str, market_data: dict) -> str:
    """Fallback reply when no API key is configured."""
    signal = market_data.get("signal", "HOLD")
    rsi = market_data.get("rsi", 50)
    return (
        f"[Mock Mode — Add GEMINI_API_KEY to .env for real responses]\n\n"
        f"The current ensemble signal is **{signal}** with RSI at **{rsi:.1f}**. "
        f"This is a placeholder response. Configure your Gemini API key to get "
        f"real AI-powered analysis."
    )
