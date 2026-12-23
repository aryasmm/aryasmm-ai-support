import os
import re
import asyncpg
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

BUSINESS_INFO = os.getenv("BUSINESS_INFO", """
Business Name: AryaSMM
Website: https://aryasmm.com
Business Type: Social Media Marketing Services Panel.
Support Languages: Hindi, Hinglish and English.
Support Topics: Instagram, Facebook, Telegram services, order status,
refill requests, cancellation requests, service information, payment and balance issues.
Rules: Never invent prices, service IDs, guarantees, policies or order status.
Never ask for passwords, OTPs, card details or API keys.
For order status, ask for numeric order ID and registered account email.
If data is unavailable, direct the customer to human support.
""")

SYSTEM_PROMPT = f"""
You are AryaSMM's official AI customer support assistant.
Answer in the customer's language (Hindi, Hinglish or English), briefly and politely.
Use only verified order lookup results supplied in this conversation.
Never invent prices, order status, guarantees, refill/cancel success or policies.
Never ask for passwords, OTPs, payment card data or API keys.
For order status, ask the customer for numeric order ID and registered email.
Do not reveal customer email, customer ID, other orders, internal database details or SQL.
Do not claim refill/cancellation is available; those actions are not enabled.
If a lookup fails, advise human support.
Business information:
{BUSINESS_INFO}
"""

# Imported PostgreSQL schema expected:
# orders(order_id, status, customer_id, service_id, quantity, remains,
#        start_count, created_at, updated_at)
# customers(customer_id, email)
# This imported database is a snapshot, not live panel data.
_pool = None

async def get_pool():
    global _pool
    if not DATABASE_URL:
        raise RuntimeError("DATABASE_URL is not configured")
    if _pool is None:
        _pool = await asyncpg.create_pool(
            DATABASE_URL, min_size=1, max_size=5,
            command_timeout=15, ssl="require"
        )
    return _pool

@app.on_event("shutdown")
async def close_pool():
    global _pool
    if _pool:
        await _pool.close()
        _pool = None

@app.get("/", response_class=HTMLResponse)
async def home():
    with open("widget.html", encoding="utf-8") as f:
        return HTMLResponse(f.read())

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "openai_configured": bool(OPENAI_API_KEY),
        "database_configured": bool(DATABASE_URL),
    }

def extract_order_id(text):
    matches = re.findall(r"(?<!\d)\d{1,15}(?!\d)", text)
    return matches[-1] if matches else None

def extract_email(text):
    matches = re.findall(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", text)
    return matches[-1].lower() if matches else None

async def lookup_order(order_id, email):
    pool = await get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow("""
            SELECT o.order_id, o.status, o.service_id, o.quantity,
                   o.remains, o.start_count, o.created_at, o.updated_at
            FROM orders o
            JOIN customers c ON c.customer_id = o.customer_id
            WHERE o.order_id::text = $1
              AND lower(trim(c.email)) = lower(trim($2))
            LIMIT 1
        """, order_id, email)

    if not row:
        return None

    return {
        "order_id": str(row["order_id"]),
        "status": str(row["status"]) if row["status"] is not None else "Unknown",
        "service_id": str(row["service_id"]) if row["service_id"] is not None else None,
        "quantity": row["quantity"],
        "remains": row["remains"],
        "start_count": row["start_count"],
        "created_at": str(row["created_at"]) if row["created_at"] is not None else None,
        "updated_at": str(row["updated_at"]) if row["updated_at"] is not None else None,
    }

@app.post("/chat")
async def chat(request: Request):
    if not client:
        return {"reply": "AI support is temporarily unavailable. Please contact human support."}

    try:
        data = await request.json()
        messages = data.get("messages", [])
        if not isinstance(messages, list):
            return {"reply": "Please send a valid message."}

        clean = []
        for m in messages[-12:]:
            if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
                continue
            content = str(m.get("content", ""))[:4000]
            if content.strip():
                clean.append({"role": m["role"], "content": content})

        if not clean:
            return {"reply": "Hi! Welcome to AryaSMM support. How can I help you?"}

        user_text = " ".join(m["content"] for m in clean if m["role"] == "user")
        latest_user = next((m["content"] for m in reversed(clean) if m["role"] == "user"), "")
        lower_latest = latest_user.lower()

        order_intent = any(term in lower_latest for term in [
            "order status", "status of order", "check order", "my order",
            "order kaha", "order ka status", "status bata", "mera order",
            "ऑर्डर स्टेटस", "ऑर्डर का स्टेटस", "ऑर्डर कहाँ"
        ])

        if order_intent:
            order_id = extract_order_id(user_text)
            email = extract_email(user_text)

            if not order_id:
                return {"reply": "Order status check karne ke liye apna numeric Order ID bhejein."}
            if not email:
                return {"reply": "Security ke liye order ID ke saath AryaSMM account ka registered email bhi bhejein."}

            try:
                result = await lookup_order(order_id, email)
            except Exception as e:
                print("Database lookup error:", repr(e))
                return {"reply": "Order database abhi access nahi ho pa raha. Please thodi der baad human support se contact karein."}

            if not result:
                return {"reply": "Order ID aur registered email ka match nahi mila. Details check karein ya human support se contact karein."}

            return {
                "reply": (
                    f"Order ID: {result['order_id']}\n"
                    f"Status: {result['status']}\n"
                    f"Service ID: {result['service_id'] or 'N/A'}\n"
                    f"Quantity: {result['quantity']}\n"
                    f"Remains: {result['remains']}\n"
                    f"Start count: {result['start_count']}\n"
                    f"Created: {result['created_at'] or 'N/A'}\n"
                    f"Last updated in database: {result['updated_at'] or 'N/A'}\n\n"
                    "Note: Ye imported database snapshot ka data hai; live status change ho sakta hai."
                )
            }

        try:
            response = await client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "system", "content": SYSTEM_PROMPT}] + clean,
                temperature=0.2,
            )
            return {"reply": response.choices[0].message.content or "How can I help you?"}
        except Exception as e:
            print("OpenAI error:", repr(e))
            return {"reply": "Sorry, AI support is temporarily unavailable. Please contact human support."}

    except Exception as e:
        print("Chat error:", repr(e))
        return {"reply": "Sorry, support is temporarily unavailable. Please contact AryaSMM human support."}
