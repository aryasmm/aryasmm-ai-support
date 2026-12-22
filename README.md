# AryaSMM Advanced AI Support Chatbot

## Includes
- Hindi/Hinglish/English customer chat widget
- OpenAI-powered answers grounded in `BUSINESS_INFO`
- Hooks for SMM panel order status, refill and cancel actions
- FastAPI backend and Render deployment blueprint

## Important before production
1. Confirm your panel API supports `status`, `refill`, and `cancel` actions and its exact request format. The sample uses the common SMM panel API format (`key`, `action`, `order`) but must be tested against your provider.
2. Set API keys only in Render Environment Variables. Never put them in GitHub or the website frontend.
3. Configure `BUSINESS_INFO` with current support hours, refund/refill rules, service descriptions, and official contact.
4. Add authentication/rate limiting and verify customer ownership before enabling account-changing actions. The starter code validates numeric order IDs but does not independently prove order ownership; do not enable live cancel/refill until panel-side safeguards and testing are done.
5. Choose a model name enabled for your OpenAI API account in `OPENAI_MODEL`; the sample default may need changing.

## Deploy
- Upload these files to a GitHub repository.
- In Render, create a Web Service from that repo.
- Render can read `render.yaml`; enter secrets in Environment Variables.
- Deploy and test `/health`, then the chat page.

## Website installation
The current widget is served from the same backend. For embedding into a separate site, host `widget.html` and configure the backend URL/CORS carefully; a production embed script and domain allowlist should be added.
