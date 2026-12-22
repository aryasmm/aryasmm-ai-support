
import os
import json
import re
import httpx

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from openai import AsyncOpenAI

app = FastAPI(title="AryaSMM Advanced AI Support")

# Website security / CORS
ALLOWED_ORIGINS = [
    "https://aryasmm.com",
    "https://www.aryasmm.com",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# OpenAI configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

client = (
    AsyncOpenAI(api_key=OPENAI_API_KEY)
    if OPENAI_API_KEY else None
)

# SMM Panel API
PANEL_URL = os.getenv("SMM_PANEL_API_URL", "").rstrip("/")
PANEL_KEY = os.getenv("SMM_PANEL_API_KEY", "")

# AryaSMM Knowledge Base
BUSINESS_INFO = os.getenv("BUSINESS_INFO", """
Business Name: AryaSMM
Website: https://aryasmm.com

Business Type:
Social Media Marketing Services Panel.

Support Languages:
Hindi, Hinglish and English.

Support Topics:
- Instagram services
- Facebook services
- Telegram services
- Order status
- Refill requests
- Cancellation requests
- Service information
- Payment and balance issues

Support Rules:
- Never invent prices or service IDs.
- Never invent order status or delivery times.
- Never promise refill or cancellation success.
- Never invent guarantees or refund policies.
- If exact information is unavailable, ask the customer to contact human support.
- Do not ask for passwords, OTPs, card details or API keys.
- For order-related requests, ask for a numeric order ID.
- Explain API errors honestly.
- Reply briefly and professionally.
- Use the language of the customer.
""")

SYSTEM_PROMPT = """
You are AryaSMM's official AI customer support assistant.

Your responsibilities:
1. Help customers with AryaSMM services.
2. Explain available policies using the business information.
3. Help customers check their order status.
4. Help with refill and cancellation requests.
5. Handle payment questions safely.
6. Escalate unresolved issues to human support.

Communication:
- Reply in Hindi, Hinglish or English according to the customer.
- Keep replies short, polite and professional.
- Use simple language.
- Ask for an order ID when required.
- Never invent prices, order status, service guarantees or policies.
- Never claim an action succeeded unless the panel API confirms it.
- Never request customer passwords, OTPs, payment card data or API keys.
- If panel information is unavailable, explain that human support is required.

Action rules:
- Use order_status only when a customer asks about an order.
- Use refill_order only when a customer explicitly requests a refill.
- Use cancel_order only when a customer explicitly requests cancellation.
- Ask for the numeric order ID if missing.
- Never cancel or refill an order based only on a general question.
- If an action fails, explain that it could not be completed.

Business Information:
""" + BUSINESS_INFO


# Panel API request
async def panel_request(action, order_id):
    if not PANEL_URL or not PANEL_KEY:
        return {
            "success": False,
            "error": "Panel API is not configured. Human support is required."
        }

    payload = {
        "key": PANEL_KEY,
        "action": action,
        "order": order_id
    }

    try:
        async with httpx.AsyncClient(timeout=25) as http:
            response = await http.post(
                PANEL_URL,
                data=payload
            )

            response.raise_for_status()
            result = response.json()

            # Do not treat provider errors as successful actions.
            if isinstance(result, dict) and result.get("error"):
                return {
                    "success": False,
                    "error": str(result["error"])
                }

            return {
                "success": True,
                "data": result
            }

    except Exception as e:
        print("Panel API error:", repr(e))

        return {
            "success": False,
            "error": "Panel API request failed. Human support is required."
        }


# Website
@app.get("/", response_class=HTMLResponse)
async def home():
    with open("widget.html", encoding="utf-8") as f:
        return HTMLResponse(f.read())


# Health check
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "openai_configured": bool(OPENAI_API_KEY),
        "panel_configured": bool(PANEL_URL and PANEL_KEY)
    }


# Chat
@app.post("/chat")
async def chat(request: Request):
    if not client:
        return {"reply": "AI support is temporarily unavailable. Please contact human support."}

    try:
        data = await request.json()
        messages = data.get("messages", [])

        if not isinstance(messages, list):
            return {"reply": "Please send a valid message."}

        # Keep only user and assistant messages.
        clean = []

        for m in messages[-12:]:
            if not isinstance(m, dict):
                continue

            role = m.get("role")

            if role not in ("user", "assistant"):
                continue

            content = str(m.get("content", ""))[:4000]

            if content.strip():
                clean.append({
                    "role": role,
                    "content": content
                })

        if not clean:
            return {
                "reply": "Hi! Welcome to AryaSMM support. How can I help you?"
            }

        latest_user = next(
            (m["content"] for m in reversed(clean)
             if m["role"] == "user"),
            ""
        )

        # Require order ID in the customer's actual messages.
        user_text = " ".join(
            m["content"] for m in clean
            if m["role"] == "user"
        )

        def valid_order_id(order_id):
            order_id = str(order_id).strip()

            if not order_id.isdigit():
                return False

            return order_id in re.findall(r"\b\d{1,15}\b", user_text)

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "order_status",
                    "description": "Check a customer's order status. Only when the customer asks about an order.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "order_id": {"type": "string"}
                        },
                        "required": ["order_id"],
                        "additionalProperties": False
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "refill_order",
                    "description": "Submit a refill request only when the customer explicitly requests a refill.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "order_id": {"type": "string"}
                        },
                        "required": ["order_id"],
                        "additionalProperties": False
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "cancel_order",
                    "description": "Submit a cancellation request only when the customer explicitly requests cancellation.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "order_id": {"type": "string"}
                        },
                        "required": ["order_id"],
                        "additionalProperties": False
                    }
                }
            }
        ]

        response = await client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT}
            ] + clean,
            tools=tools,
            tool_choice="auto"
        )

        msg = response.choices[0].message

        if not msg.tool_calls:
            return {
                "reply": msg.content or "How can I help you?"
            }

        tool_results = []

        for call in msg.tool_calls:
            try:
                args = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}

            order_id = str(args.get("order_id", "")).strip()
            action_name = call.function.name

            if not valid_order_id(order_id):
                result = {
                    "success": False,
                    "error": "Please provide a valid order ID in your message."
                }

            elif action_name == "order_status":
                result = await panel_request("status", order_id)

            elif action_name == "refill_order":
                # Require explicit customer refill intent.
                intent = latest_user.lower()

                if not any(word in intent for word in [
                    "refill", "refill kar", "refill chahiye",
                    "रिफिल", "रिफिल चाहिए"
                ]):
                    result = {
                        "success": False,
                        "error": "Please confirm that you want a refill."
                    }
                else:
                    result = await panel_request("refill", order_id)

            elif action_name == "cancel_order":
                intent = latest_user.lower()

                if not any(word in intent for word in [
                    "cancel", "cancel kar", "cancel karo",
                    "रद्द", "कैंसल", "cancel करना"
                ]):
                    result = {
                        "success": False,
                        "error": "Please confirm that you want to cancel this order."
                    }
                else:
                    result = await panel_request("cancel", order_id)

            else:
                result = {
                    "success": False,
                    "error": "Unsupported action."
                }

            tool_results.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(result, ensure_ascii=False)
            })

        # Follow-up AI response with panel results.
        follow = await client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT}
            ] + clean + [
                msg.model_dump(exclude_none=True)
            ] + tool_results
        )

        reply = (
            follow.choices[0].message.content
            or "I couldn't complete that request. Please contact human support."
        )

        return {"reply": reply}

    except Exception as e:
        print("Chat error:", repr(e))

        return {
            "reply": "Sorry, support is temporarily unavailable. Please contact AryaSMM human support."
        }
