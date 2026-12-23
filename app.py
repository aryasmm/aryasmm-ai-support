import os
import re
import json
import asyncpg
from typing import List, Literal
from pydantic import BaseModel, Field
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from openai import AsyncOpenAI

app = FastAPI(title="AryaSMM Advanced AI Support")

ALLOWED_ORIGINS = ["https://aryasmm.com", "https://www.aryasmm.com"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
DATABASE_URL = os.getenv("DATABASE_URL", "")
client = AsyncOpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None
_pool = None

BUSINESS_INFO = os.getenv("BUSINESS_INFO", """
Business Name: AryaSMM
Website: https://aryasmm.com
Business Type: Social Media Marketing Services Panel.
Support Languages: Hindi, Hinglish and English.
Support Topics: Instagram, Facebook, Telegram services; order status; refill/cancellation requests; service information; payment and balance issues.
Rules: Never invent prices, service IDs, order status, delivery times, guarantees, refunds, or policies. If unavailable, direct the customer to human support. Never ask for passwords, OTPs, card data, or API keys. For order status, ask for numeric order ID and registered account email. Do not expose customer emails, IDs, other orders, internal database details, or credentials.
""")

SYSTEM_PROMPT = f"""
You are AryaSMM's official AI customer support assistant.
Reply briefly and professionally in the customer's language (Hindi, Hinglish, or English).
Use only verified order lookup results included in the conversation. Never invent order status, price, guarantee, delivery time, refill or cancellation success.
For order status, request both the numeric order ID and registered account email.
Never reveal another customer's information or internal database details.
Never request passwords, OTPs, card details, or API keys.
If lookup fails, tell the customer to contact human support.
Business information:
{BUSINESS_INFO}
"""

class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)

class ChatRequest(BaseModel):
    messages: List[ChatMessage] = Field(min_length=1, max_length=12)

async def get_pool():
    global _pool
    if not DATABASE_URL:
        raise RuntimeError("DATABASE_URL not configured")
    if _pool is None:
        _pool = await asyncpg.create_pool(DATABASE_URL, min_size=1, max_size=5, command_timeout=15)
    return _pool

@app.on_event("shutdown")
async def close_pool():
    global _pool
    if _pool:
        await _pool.close()
        _pool = None

@app.get("/", response_class=HTMLResponse)
async def home():
    try:
        with open("widget.html", encoding="utf-8") as f:
            return HTMLResponse(f.read())
    except FileNotFoundError:
        return HTMLResponse("<h2>AryaSMM AI Support API is running</h2>")

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "openai_configured": bool(OPENAI_API_KEY),
        "database_configured": bool(DATABASE_URL)
    }

def extract_order_id(text: str):
    match = re.search(r"\b\d{1,15}\b", text)
    return match.group(0) if match else None

def extract_email(text: str):
    match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
    return match.group(0).lower() if match else None

async def lookup_order(order_id: str, email: str):
    pool = await get_pool()
    # Expected imported schema: orders(order_id, status, customer_id, service_id,
    # quantity, remains, start_count, created_at, updated_at)
    # customers(customer_id, email). Only select minimum required fields.
    async with pool.acquire() as conn:
        row = await conn.fetchrow("""
            SELECT o.order_id, o.status, o.service_id, o.quantity, o.remains,
                   o.start_count, o.created_at, o.updated_at
            FROM orders o
            JOIN customers c ON c.customer_id = o.customer_id
            WHERE o.order_id = $1
              AND LOWER(c.email) = LOWER($2)
            LIMIT 1
        """, order_id, email)
    if not row:
        return None
    return dict(row)

@app.post("/chat")
async def chat(data: ChatRequest):
    if not client:
        return {"reply": "AI support is temporarily unavailable. Please contact human support."}

    clean = [{"role": m.role, "content": m.content} for m in data.messages]
    latest_user = next((m["content"] for m in reversed(clean) if m["role"] == "user"), "")
    all_user_text = " ".join(m["content"] for m in clean if m["role"] == "user")

    # If customer is asking about status and has supplied order ID + email,
    # perform ownership-verified database lookup before asking AI to respond.
    status_intent = any(w in latest_user.lower() for w in [
        "status", "order", "track", "where is", "check order",
        "ऑर्डर", "स्टेटस", "कहाँ", "कहा", "चेक"
    ])
    order_id = extract_order_id(all_user_text)
    email = extract_email(all_user_text)
    lookup_context = ""

    if status_intent:
        if not order_id or not email:
            lookup_context = (
                "\nSystem note: Order status lookup requires both numeric order ID "
                "and registered account email. Ask customer for whichever is missing."
            )
        else:
            try:
                order = await lookup_order(order_id, email)
                if order:
                    # Only give AI the matching order's status fields, not customer email.
                    lookup_context = "\nVerified matching order data: " + json.dumps(
                        order, default=str, ensure_ascii=False
                    )
                else:
                    lookup_context = (
                        "\nSystem note: No order matched this order ID and registered email. "
                        "Do not disclose whether the ID or email separately exists. "
                        "Ask the customer to verify details or contact human support."
                    )
            except Exception as e:
                print("Order lookup error:", repr(e))
                lookup_context = (
                    "\nSystem note: Order database lookup is temporarily unavailable. "
                    "Do not guess. Direct customer to human support."
                )

    try:
        response = await client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "system", "content": SYSTEM_PROMPT + lookup_context}] + clean,
            temperature=0.2,
        )
        return {"reply": response.choices[0].message.content or "How can I help you?"}
    except Exception as e:
        print("OpenAI chat error:", repr(e))
        return {"reply": "Sorry, support is temporarily unavailable. Please contact AryaSMM human support."}
