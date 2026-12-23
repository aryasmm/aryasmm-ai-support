import os
import re
import asyncpg
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from openai import AsyncOpenAI

app = FastAPI(title="AryaSMM Advanced AI Support")

# Render environment variables
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
DATABASE_URL = os.getenv("DATABASE_URL", "")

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
Business type: Social Media Marketing Services Panel.
Support languages: Hindi, Hinglish, and English.
Help with services, order status, and general panel questions.
Never invent prices, service IDs, guarantees, refill/cancel results, or order statuses.
Never ask for passwords, OTPs, payment card details, or API keys.
Order lookup requires an order ID and the registered account email.
The orders database is an imported snapshot, not live panel data. Explain that status
may have changed after the latest import.
If no matching record is found or database lookup fails, direct the customer to human support.
Refill and cancellation actions are not enabled; do not claim they were performed.
"""

SYSTEM_PROMPT = f"""
You are AryaSMM's official AI customer support assistant.
Reply briefly, politely, and in the customer's language: Hindi, Hinglish, or English.
Never invent order information or claim to have checked an order without verified data
provided in this conversation.
Never disclose customer email, customer ID, other customers' records, database details,
or secrets.
Do not claim refill or cancellation has been performed.
If you cannot resolve a request, advise contacting AryaSMM human support.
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


# Safe database diagnostic: reveals database name and public table names only.
@app.get("/db-check")
async def db_check():
    try:
        pool = await get_pool()

        async with pool.acquire() as connection:
            db_name = await connection.fetchval("SELECT current_database()")
            tables = await connection.fetch("""
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = 'public'
                  AND table_type = 'BASE TABLE'
                ORDER BY table_name
            """)

        return {
            "database_connected": True,
            "database_name": db_name,
            "tables": [row["table_name"] for row in tables],
        }

    except Exception:
        # Do not expose credentials, SQL, or internal exception details.
        return {
            "database_connected": False,
            "message": "Database connection or query failed. Check Render logs privately.",
        }


def extract_order_id(text: str):
    # Order numbers are standalone numbers with at least five digits.
    match = re.search(r"(?<!\d)(\d{5,})(?!\d)", text)
    return match.group(1) if match else None


def extract_email(text: str):
    match = re.search(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", text, re.I)
    return match.group(0).strip().lower() if match else None


async def lookup_order(order_id: str, email: str):
    """
    This query assumes PostgreSQL contains these tables/columns:
      orders: ID, UserID, ServiceID, Status, Quantity, Remains,
              StartCount, CreatedAt, UpdatedAt
      customers: ID, Email

    The SQL dump's original users table used Name/Email and ID; if your
    PostgreSQL import retained different names, adjust this query to match.
    """

    pool = await get_pool()

    query = """
        SELECT
            o."ID" AS order_id,
            o."Status" AS status,
            o."ServiceID" AS service_id,
            o."Quantity" AS quantity,
            o."Remains" AS remains,
            o."StartCount" AS start_count,
            o."CreatedAt" AS created_at,
            o."UpdatedAt" AS updated_at
        FROM public.orders AS o
        INNER JOIN public.customers AS c
            ON c."ID" = o."UserID"
        WHERE o."ID"::text = $1
          AND lower(trim(c."Email")) = lower(trim($2))
        LIMIT 1
    """

    async with pool.acquire() as connection:
        row = await connection.fetchrow(query, order_id, email)

    if not row:
        return None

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
        raise HTTPException(
            status_code=503,
            detail="AI support is not configured",
        )

    messages = [
        {"role": message.role, "content": message.content.strip()}
        for message in payload.messages
    ]

    latest_user_text = next(
        (message["content"] for message in reversed(messages)
         if message["role"] == "user"),
        "",
    )

    order_id = extract_order_id(latest_user_text)
    email = extract_email(latest_user_text)

    # Only attempt a lookup when a customer supplies an order ID.
    if order_id and not email:
        return {
            "reply": (
                "Order status check karne ke liye apna order ID aur AryaSMM account "
                "ka registered email ek hi message mein bhejein. Password ya OTP share na karein."
            )
        }

    if order_id and email:
        try:
            order = await lookup_order(order_id, email)
        except Exception:
            return {
                "reply": (
                    "Abhi order record check nahi ho pa raha. "
                    "Kripya AryaSMM human support se contact karein."
                )
            }

        if not order:
            return {
                "reply": (
                    "Is order ID aur registered email ka matching record nahi mila. "
                    "Details check karke dobara try karein, ya human support se contact karein."
                )
            }

        order_context = (
            "Verified order record from the imported database snapshot, not live panel data. "
            "Explain this data to the customer, mention that the status may have changed "
            "since the last import, and do not reveal email or customer ID.\\n"
            f"Order ID: {order['order_id']}\\n"
            f"Status: {order['status']}\\n"
            f"Quantity: {order['quantity']}\\n"
            f"Remains: {order['remains']}\\n"
            f"Start count: {order['start_count']}\\n"
            f"Last record update: {order['updated_at']}"
        )

        messages.append({
            "role": "assistant",
            "content": order_context,
        })

    try:
        response = await client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + messages,
            temperature=0.3,
            max_tokens=450,
        )

        reply = (
            response.choices[0].message.content
            or "Sorry, I could not prepare a reply."
        )

        return {"reply": reply}

    except Exception:
        return {
            "reply": (
                "Sorry, AI support is temporarily unavailable. "
                "Please try again or contact human support."
            )
        }
