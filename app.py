import os
import re
import asyncpg
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from openai import AsyncOpenAI

app = FastAPI(title="AryaSMM Advanced AI Support")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
DATABASE_URL = os.getenv("DATABASE_URL", "")

ALLOWED_ORIGINS = ["https://aryasmm.com", "https://www.aryasmm.com"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

client = AsyncOpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None
_pool = None

BUSINESS_INFO = """
AryaSMM is a social media marketing services panel at https://aryasmm.com.
Support languages: Hindi, Hinglish, and English.
Help with general panel questions and order status.
Never invent prices, service IDs, guarantees, refill/cancel results, or order statuses.
Never ask for passwords, OTPs, payment card details, or API keys.
Order lookup requires order ID plus the registered account email.
Order data comes from an imported snapshot, not live panel data; status may have changed since import.
Refill and cancellation are not enabled; never claim they were performed.
If lookup fails or no match is found, direct the customer to human support.
"""

SYSTEM_PROMPT = f"""
You are AryaSMM's official AI customer support assistant.
Reply briefly, politely, and in the customer's language (Hindi, Hinglish, or English).
Never invent order information or claim to check an order without verified data.
Never disclose customer email, customer ID, other customers' records, database details, or secrets.
Never claim refill or cancellation was performed.
For unresolved requests, advise contacting AryaSMM human support.
Business information:
{BUSINESS_INFO}
"""

class ChatMessage(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., min_length=1, max_length=4000)

class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1, max_length=20)

async def get_pool():
    global _pool
    if not DATABASE_URL:
        raise RuntimeError("DATABASE_URL is not configured")
    if _pool is None:
        _pool = await asyncpg.create_pool(
            DATABASE_URL, min_size=1, max_size=5, command_timeout=15, ssl="require"
        )
    return _pool

@app.on_event("shutdown")
async def close_pool():
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None

def extract_order_id(text):
    match = re.search(r"(?<!\d)(\d{5,})(?!\d)", text or "")
    return match.group(1) if match else None

def extract_email(text):
    match = re.search(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", text or "", re.I)
    return match.group(0).strip().lower() if match else None

async def lookup_order(order_id, email):
    pool = await get_pool()
    async with pool.acquire() as conn:
        # Verified schema: arya_orders_snapshot(order_id, customer_id, service_id,
        # status, link, quantity, start_count, remains, created_at, updated_at)
        # and arya_customer_email_snapshot(customer_id, email).
        row = await conn.fetchrow("""
            SELECT
                o.order_id,
                o.status,
                o.quantity,
                o.remains,
                o.start_count,
                o.updated_at
            FROM public.arya_orders_snapshot AS o
            WHERE o.order_id::text = $1
              AND EXISTS (
                  SELECT 1
                  FROM public.arya_customer_email_snapshot AS e
                  WHERE e.customer_id::text = o.customer_id::text
                    AND lower(trim(e.email)) = $2
              )
            LIMIT 1
        """, str(order_id), email.lower().strip())

        if not row:
            return None
        return dict(row)

@app.get("/")
async def home():
    return {"status": "AryaSMM AI Support is running"}

@app.get("/health")
async def health():
    return {
        "status": "ok",
        "openai_configured": bool(OPENAI_API_KEY),
        "database_configured": bool(DATABASE_URL),
    }

@app.get("/db-check")
async def db_check():
    """Safe diagnostics: table names, column names and row counts only."""
    try:
        pool = await get_pool()
        async with pool.acquire() as conn:
            db_name = await conn.fetchval("SELECT current_database()")
            tables = await conn.fetch("""
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = 'public' AND table_type = 'BASE TABLE'
                ORDER BY table_name
            """)
            result = []
            for row in tables:
                table_name = row["table_name"]
                columns = await conn.fetch("""
                    SELECT column_name
                    FROM information_schema.columns
                    WHERE table_schema = 'public' AND table_name = $1
                    ORDER BY ordinal_position
                """, table_name)
                safe_table = '"' + table_name.replace('"', '""') + '"'
                count = await conn.fetchval(f"SELECT COUNT(*) FROM public.{safe_table}")
                result.append({
                    "table": table_name,
                    "columns": [col["column_name"] for col in columns],
                    "row_count": count,
                })
            return {"database_connected": True, "database_name": db_name, "tables": result}
    except Exception:
        return {"database_connected": False, "error": "Database diagnostic failed. Check Render logs."}

@app.post("/chat")
async def chat(payload: ChatRequest):
    if not client:
        raise HTTPException(status_code=503, detail="AI support is not configured")

    messages = [{"role": m.role, "content": m.content.strip()} for m in payload.messages]
    latest_user_text = next(
        (m["content"] for m in reversed(messages) if m["role"] == "user"), ""
    )

    order_id = extract_order_id(latest_user_text)
    email = extract_email(latest_user_text)

    if order_id and not email:
        return {"reply": "Order status check ke liye Order ID aur AryaSMM account ka registered email ek hi message mein bhejein. Password ya OTP share na karein."}

    if order_id and email:
        try:
            order = await lookup_order(order_id, email)
        except Exception:
            return {"reply": "Abhi order record check nahi ho pa raha. Kripya AryaSMM human support se contact karein."}

        if not order:
            return {"reply": "Is Order ID aur registered email ka matching record nahi mila. Details check karke dobara try karein, ya human support se contact karein."}

        order_context = (
            "Verified order record from an imported snapshot, not live panel data. "
            "Tell the customer the status may have changed since import. Do not disclose email/customer ID.\n"
            f"Order ID: {order['order_id']}\n"
            f"Status: {order['status']}\n"
            f"Quantity: {order['quantity']}\n"
            f"Remains: {order['remains']}\n"
            f"Start count: {order['start_count']}\n"
            f"Last record update: {order['updated_at']}"
        )
        messages.append({"role": "assistant", "content": order_context})

    try:
        response = await client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + messages,
            temperature=0.3,
            max_tokens=450,
        )
        reply = response.choices[0].message.content or "Sorry, I could not prepare a reply."
        return {"reply": reply}
    except Exception:
        return {"reply": "Sorry, AI support is temporarily unavailable. Please try again or contact human support."}
