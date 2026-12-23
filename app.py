import os
import re
import asyncpg
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from openai import AsyncOpenAI

app = FastAPI(title="AryaSMM Advanced AI Support")

# Render Environment Variables
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
DATABASE_URL = os.getenv("DATABASE_URL", "")

# Allow the AryaSMM website widget to call this backend.
ALLOWED_ORIGINS = [
    "https://aryasmm.com",
    "https://www.aryasmm.com",
]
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
Business: AryaSMM
Website: https://aryasmm.com
Business type: Social Media Marketing Services Panel
Support languages: Hindi, Hinglish, and English.
Help with services, orders, order status, and general panel questions.
Never invent prices, service IDs, guarantees, refill/cancel results, or order statuses.
Never ask customers for passwords, payment card details, API tokens, or OTPs.
For order lookup, require an order ID and the email registered on the AryaSMM account.
If the database lookup is unavailable or no match is found, direct the customer to human support.
The database is an imported snapshot, not live panel data; clearly say that status is from the latest imported record.
"""

SYSTEM_PROMPT = f"""
You are AryaSMM's official AI customer support assistant.
Reply briefly and helpfully in the customer's language (Hindi, Hinglish, or English).
Do not claim that you checked an order unless verified order data is included in the current conversation.
Do not reveal customer email, customer ID, other orders, internal database details, or secrets.
Do not claim that refill/cancellation has been performed. Those actions are not enabled.
If order lookup is unavailable, ask the customer to contact human support.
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
        # Render PostgreSQL URLs are normally accepted directly by asyncpg.
        # If your URL includes a query string unsupported by asyncpg, use the
        # Render Internal Database URL without extra query parameters.
        _pool = await asyncpg.create_pool(
            DATABASE_URL,
            min_size=1,
            max_size=5,
            command_timeout=15,
            ssl="require",
        )
    return _pool


@app.on_event("shutdown")
async def close_pool():
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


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


def extract_order_id(text: str):
    # Match a standalone numeric order number, usually 6+ digits.
    match = re.search(r"(?<!\\d)(\\d{5,})(?!\\d)", text)
    return match.group(1) if match else None


def extract_email(text: str):
    match = re.search(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\\.[A-Z]{2,}", text, re.I)
    return match.group(0).strip().lower() if match else None


async def lookup_order(order_id: str, email: str):
    """
    Expected imported PostgreSQL tables:
      orders(order_id, status, customer_id, service_id, quantity,
             remains, start_count, created_at, updated_at)
      customers(customer_id, email)

    If your import used different table/column names, adjust this SQL to
    match the actual schema before using order lookup with customers.
    """
    pool = await get_pool()
    query = """
        SELECT
            o.order_id,
            o.status,
            o.service_id,
            o.quantity,
            o.remains,
            o.start_count,
            o.created_at,
            o.updated_at
        FROM orders AS o
        INNER JOIN customers AS c
            ON c.customer_id = o.customer_id
        WHERE o.order_id::text = $1
          AND lower(trim(c.email)) = lower(trim($2))
        LIMIT 1
    """
    async with pool.acquire() as connection:
        row = await connection.fetchrow(query, order_id, email)

    if not row:
        return None

    # Only return the minimum customer-facing order information.
    return {
        "order_id": str(row["order_id"]),
        "status": str(row["status"] or "Unknown"),
        "service_id": str(row["service_id"]) if row["service_id"] is not None else None,
        "quantity": int(row["quantity"]) if row["quantity"] is not None else None,
        "remains": int(row["remains"]) if row["remains"] is not None else None,
        "start_count": int(row["start_count"]) if row["start_count"] is not None else None,
        "created_at": str(row["created_at"]) if row["created_at"] is not None else None,
        "updated_at": str(row["updated_at"]) if row["updated_at"] is not None else None,
    }


@app.post("/chat")
async def chat(payload: ChatRequest):
    if not client:
        raise HTTPException(status_code=503, detail="AI support is not configured")

    messages = [{"role": m.role, "content": m.content.strip()} for m in payload.messages]
    latest_user_text = next(
        (m["content"] for m in reversed(messages) if m["role"] == "user"),
        "",
    )

    # If a user gives an order number, require their registered email to verify ownership.
    order_id = extract_order_id(latest_user_text)
    email = extract_email(latest_user_text)

    if order_id and not email:
        return {
            "reply": "Order status check karne ke liye apna order ID aur AryaSMM account ka registered email ek hi message mein bhejein. Please password ya OTP share na karein."
        }

    if order_id and email:
        try:
            order = await lookup_order(order_id, email)
        except Exception:
            # Do not expose DB error messages, SQL, or credentials to customers.
            return {
                "reply": "Abhi order record check nahi ho pa raha. Kripya AryaSMM human support se contact karein."
            }

        if not order:
            return {
                "reply": "Is order ID aur registered email ka matching record nahi mila. Details check karke dobara try karein, ya human support se contact karein."
            }

        order_context = (
            "Verified order record from the imported database snapshot (not live panel data):\\n"
            f"Order ID: {order['order_id']}\\n"
            f"Status: {order['status']}\\n"
            f"Quantity: {order['quantity']}\\n"
            f"Remains: {order['remains']}\\n"
            f"Start count: {order['start_count']}\\n"
            f"Last record update: {order['updated_at']}\\n"
            "Explain this data to the customer. Mention it is from the latest imported snapshot "
            "and may not reflect a newer live status. Do not show registered email or customer ID."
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
        return {
            "reply": "Sorry, AI support is temporarily unavailable. Please try again or contact human support."
        }
