"""
TrendSpeak AI Engine for generating plain-language explanations
using Google's Gemini API.
"""
import os
import random
from google import genai
from google.genai import types

def generate_explanation(signal_data: dict) -> dict:
    """
    Generate a beginner-friendly explanation and risk rating using Gemini.
    Falls back to a mock string if API key is not configured.
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    
    # Mock fallback if no API key is provided
    if not api_key or api_key.strip() == "":
        return _mock_explanation(signal_data)
        
    try:
        client = genai.Client(api_key=api_key)
        
        prompt = _build_prompt(signal_data)
        
        # We output as JSON so it is strictly structured
        response = client.models.generate_content(
            model='gemini-2.0-flash-exp',
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema={
                    "type": "OBJECT",
                    "properties": {
                        "explanation": {"type": "STRING"},
                        "risk_rating": {"type": "STRING", "enum": ["Low", "Medium", "High"]}
                    },
                    "required": ["explanation", "risk_rating"]
                },
                temperature=0.3
            )
        )
        
        import json
        result = json.loads(response.text)
        return {
            "explanation": result.get("explanation", _mock_explanation(signal_data)["explanation"]),
            "risk_rating": result.get("risk_rating", "Medium")
        }
        
    except Exception as e:
        print(f"LLM Error: {e}")
        return _mock_explanation(signal_data)

def _build_prompt(data: dict) -> str:
    sentiment = data.get('sentiment', {})
    return f"""
You are a friendly, encouraging financial analyst built to help beginners understand crypto trading signals.
Analyze the following metrics for {data.get("symbol", "the asset")}:
- Current Price: ${data.get("price", 0)}
- 24h Change: {data.get("price_change_pct", 0)}%
- RSI (14): {data.get("rsi_value", "Unknown")}
- MACD: {data.get("macd_value", "Unknown")}
- Ensemble Bot Signal: {data.get("signal", "HOLD")} (Confidence: {data.get("confidence", 0)}%)
- Market Sentiment: {sentiment.get("label", "Neutral")} (Score: {sentiment.get("compound", 0)}, based on {sentiment.get("count", 0)} news articles)

In 2-3 simple, beginner-friendly sentences, explain what this means.
Avoid overly complex jargon. Give a final recommendation on what action to take, but always wrap it in a brief, responsible risk note.
Also provide a 'risk_rating' of Low, Medium, or High based on the volatility and conflicting signals.
"""

def _mock_explanation(data: dict) -> dict:
    """Fallback if the LLM fails or is unconfigured."""
    sig = data.get("signal", "HOLD")
    sym = data.get("symbol", "Crypto")
    conf = data.get("confidence", 50)
    
    if sig == "BUY" and conf > 70:
        exp = f"Mock AI: The momentum for {sym} is looking great! The MACD is crossing upwards and it hasn't hit overbought territory yet. It might be a good time to buy, but remember crypto is volatile!"
        risk = "Low"
    elif sig == "SELL":
        exp = f"Mock AI: {sym} is showing some weakness indicator-wise. The RSI is dropping and our ensemble bot suggests playing it safe. Consider holding off or taking profits if you're in the green."
        risk = "Medium"
    else:
        exp = f"Mock AI: {sym} is currently giving mixed signals, hovering around the neutral zone. It's best to wait and see how the trend develops before making any big moves."
        risk = "Low"

    return {"explanation": exp, "risk_rating": risk}
