import os, json, httpx
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI

app = FastAPI(title="AryaSMM Advanced AI Support")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
PANEL_URL = os.getenv("SMM_PANEL_URL", "").rstrip("/")
PANEL_KEY = os.getenv("SMM_PANEL_API_KEY", "")
BUSINESS_INFO = os.getenv("BUSINESS_INFO", """
AryaSMM is a social media marketing services panel.
Support topics include services, prices, order status, refill and cancellation.
If details are not available, ask the customer for their order ID or direct them to human support.
Never invent order status, delivery times, guarantees, or prices.
""")

SYSTEM_PROMPT = """You are AryaSMM's friendly, professional customer-support chatbot.
Reply in the customer's language (Hindi, Hinglish, or English), briefly and clearly.
Use the supplied business information. Never make up prices, service guarantees, order progress, or policy.
For account-specific requests, use the backend tools only after obtaining the required order ID.
Never ask customers for passwords, OTPs, payment card data, or API keys.
If you cannot resolve a request, say that human support will need to review it.
Business information:
""" + BUSINESS_INFO

async def panel_request(payload):
    if not PANEL_URL or not PANEL_KEY:
        return {"error":"Panel API is not configured yet. Human support is required."}
    payload["key"] = PANEL_KEY
    async with httpx.AsyncClient(timeout=20) as http:
        r = await http.post(PANEL_URL, data=payload)
        r.raise_for_status()
        return r.json()

@app.get("/", response_class=HTMLResponse)
async def home():
    return HTMLResponse(open("widget.html", encoding="utf-8").read())

@app.get("/health")
async def health():
    return {"status":"ok"}

@app.post("/chat")
async def chat(request: Request):
    data = await request.json()
    messages = data.get("messages", [])
    if not messages:
        return JSONResponse({"reply":"Hi! Welcome to AryaSMM support. How can I help you?"})
    # Keep the conversation bounded; don't trust client-supplied system messages.
    clean = [{"role":m["role"],"content":str(m.get("content",""))[:4000]}
             for m in messages[-12:] if m.get("role") in ("user","assistant")]
    tools = [
      {"type":"function","function":{"name":"order_status","description":"Fetch status for a customer's order ID from the connected SMM panel.","parameters":{"type":"object","properties":{"order_id":{"type":"string"}},"required":["order_id"]}}},
      {"type":"function","function":{"name":"refill_order","description":"Submit a refill request for an order, only when customer clearly asks for refill.","parameters":{"type":"object","properties":{"order_id":{"type":"string"}},"required":["order_id"]}}},
      {"type":"function","function":{"name":"cancel_order","description":"Submit a cancellation request only when customer clearly asks to cancel.","parameters":{"type":"object","properties":{"order_id":{"type":"string"}},"required":["order_id"]}}}
    ]
    try:
        response = client.chat.completions.create(
            model=MODEL, messages=[{"role":"system","content":SYSTEM_PROMPT}]+clean,
            tools=tools, tool_choice="auto"
        )
        msg=response.choices[0].message
        if msg.tool_calls:
            tool_results=[]
            for call in msg.tool_calls:
                args=json.loads(call.function.arguments or "{}")
                order_id=str(args.get("order_id","")).strip()
                if not order_id or not order_id.isdigit():
                    result={"error":"Please provide a valid numeric order ID."}
                elif call.function.name=="order_status":
                    result=await panel_request({"action":"status","order":order_id})
                elif call.function.name=="refill_order":
                    result=await panel_request({"action":"refill","order":order_id})
                elif call.function.name=="cancel_order":
                    result=await panel_request({"action":"cancel","order":order_id})
                else:
                    result={"error":"Unsupported action"}
                tool_results.append({"role":"tool","tool_call_id":call.id,"content":json.dumps(result)})
            follow=client.chat.completions.create(
                model=MODEL, messages=[{"role":"system","content":SYSTEM_PROMPT}]+clean+
                [{"role":"assistant","content":msg.content or "", "tool_calls":[
                    {"id":c.id,"type":"function","function":{"name":c.function.name,"arguments":c.function.arguments}}
                    for c in msg.tool_calls]}]+tool_results
            )
            reply=follow.choices[0].message.content or "I couldn't complete that. Please contact human support."
        else:
            reply=msg.content or "How can I help?"
        return {"reply":reply}
    except Exception as e:
        print("Chat error:", repr(e))
        return JSONResponse({"reply":"Sorry, support is temporarily unavailable. Please contact AryaSMM human support."}, status_code=200)
