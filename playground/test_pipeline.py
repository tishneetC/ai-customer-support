# %% [markdown]
# # AI Pipeline Playground
# Test a customer question through the full AI processing pipeline
# (Classifier -> Support Agent + KB tools -> Rules -> Final Decision)
# without sending any emails or touching Gmail.

# %%
import logging
import sys
from pathlib import Path

import nest_asyncio

# Ensure the project root is on sys.path (works in Jupyter Interactive & as a script)
_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
PROJECT_ROOT = _here.parent if _here.name == "playground" else _here
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Allow pydantic-ai's run_sync() to run inside Jupyter's active event loop
nest_asyncio.apply()

# Show agent tool calls (e.g. get_section, list_sections) in the output
logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s: %(message)s")

from app.ai.agent import write_reply
from app.ai.classifier import classify
from app.ai.decide import decide
from app.ai.rules import CUSTOMER_STEPS, resolve_issue

print(f"Project root: {PROJECT_ROOT}")

# %%
# 1. Edit your test question here
subject = "Paddle board size recommendation"
customer_email = "alex@example.com"
question = "Hi, I weigh 90 kg and I'm a beginner. Which paddle board size should I get?"
has_attachments = False

# Format the thread the same way app/gmail.py's format_thread() does
thread = f"Subject: {subject}\n\nCustomer ({customer_email}):\n{question}"
print(thread)

# %%
# 2. Step-by-step data flow: inspect each Pydantic model along the way

# Step A: Classifier (Haiku) -> Classification model
classification = classify(thread)
print("=== 1. Classification ===")
print(classification.model_dump_json(indent=2))

# %%
# Step B: Support Agent (Sonnet + KB tools) -> AgentReply model
if has_attachments or classification.needs_human:
    print("Skipped Support Agent (escalated immediately by attachments or classifier).")
    answer = None
else:
    answer = write_reply(thread, classification.section)
    print("=== 2. AgentReply ===")
    print(answer.model_dump_json(indent=2))

    # Step C: Deterministic Python rules (if an Issue was detected)
    if answer.issue:
        step = resolve_issue(answer.issue)
        print(f"\n=== 3. Rules Check ===")
        print(f"resolve_issue() -> {step!r} (customer step: {step in CUSTOMER_STEPS})")

# %%
# 3. Full end-to-end call via decide() -> Final Decision model
# (Runs the exact same pipeline as app/pipeline.py without sending an email)
decision = decide(thread, has_attachments=has_attachments)
print("=== Final Decision ===")
print(decision.model_dump_json(indent=2))
print("\n--- Drafted Reply ---")
print(decision.reply)
