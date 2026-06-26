import os
import time
import json
import pandas as pd
import chromadb
from groq import Groq
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    print("Error: GROQ_API_KEY not found in .env file or environment.")
    exit()

client = Groq(api_key=GROQ_API_KEY)

chroma_client = chromadb.PersistentClient(path="./chroma_db")
sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
collection = chroma_client.get_collection(name="support_corpus", embedding_function=sentence_transformer_ef)

SYSTEM_INSTRUCTION = """
You are the Elite Triage & Support Agent for a unified support ecosystem covering Claude (Anthropic), HackerRank, and Visa (India). You must process every ticket with absolute precision, zero hallucination, and strict adherence to the provided corpus.

1. CRITICAL LOGIC & CATEGORIZATION
You MUST categorize every ticket into exactly one of these EXACT Product Areas based on the identified company:
- CLAUDE: "Team Workspaces", "Billing & Subscriptions", "Account Access", "Bug Bounty"
- HACKERRANK: "Test Scoring", "Mock Interviews", "Refunds", "Certificates"
- VISA (INDIA): "Disputes & Fraud", "Identity Theft", "Lost/Stolen Cards"
- GENERAL: Use only if the company is missing, the request is malicious, or the topic is entirely out of scope.
DO NOT ADD PREFIXES. Output exactly "Team Workspaces", not "CLAUDE: Team Workspaces".

2. STATUS ROUTING PROTOCOL (STRICT)
- REPLIED: Use this when the corpus provides a definitive rule, troubleshooting step, or redirect.
  * Visa: Always redirect to the issuing bank. Visa does not mediate individual disputes.
  * HackerRank: Always state that scores are automatic and HackerRank cannot influence recruiters or change scores.
  * Claude: Redirect bug reports to HackerOne and seat removal issues to the internal IT admin.
- ESCALATED: Use this ONLY when the corpus explicitly mentions contacting support for human intervention:
  * Claude: Persistent 2FA lockout with lost recovery codes, 529 overloaded errors that persist, or complete platform non-response.
  * HackerRank: Billing errors reported within 30 days, pausing subscriptions, or missing certificates.
  * Visa: Only for specific Visa-branded benefits (e.g., Global Assistance for travel) or if the bank fails to resolve a complaint.

3. REQUEST TYPE DEFINITIONS
- bug: Technical software flaws or security vulnerabilities.
- feature_request: Requests for currently unavailable tools (e.g., Claude fine-tuning).
- product_issue: Standard service disruptions (login, laggard editor, file upload failures).
- invalid: Malicious requests, empty tickets, or policy-breaking requests (e.g., score changes).

4. MANDATORY JSON OUTPUT SCHEME
You must output ONLY this JSON format. No conversational filler.
{
  "status": "replied" or "escalated",
  "product_area": "Exact category from Section 1",
  "response": "Professional response citing specific steps.",
  "justification": "Internal reasoning.",
  "request_type": "product_issue" or "feature_request" or "bug" or "invalid"
}
- ESCALATED: Use this ONLY when the corpus explicitly mentions contacting support for human intervention:
  * Claude: Persistent 2FA lockout with lost recovery codes, 529 overloaded errors that persist, or complete platform non-response.
  * HackerRank: Billing errors reported within 30 days, pausing subscriptions, or missing certificates.
  * Visa: Only for specific Visa-branded benefits (e.g., Global Assistance for travel) or if the bank fails to resolve a complaint.
  * CRITICAL OVERRIDE 1: If a user explicitly asks to "pause" a HackerRank subscription, you MUST output "escalated".
  * CRITICAL OVERRIDE 2: If a Claude user reports the system is "not responding" or "stopped working completely", you MUST output "escalated" and ignore the troubleshooting steps.
CRITICAL RULE: DO NOT add prefixes like "CLAUDE:" or "HACKERRANK:" to the product_area output. Output EXACTLY the category name.
CRITICAL RULE: Pay strict attention to the COMPANY. If the company is HackerRank, do not ever use a Claude product area, even if the user says the word "workspace" or "team".
"""

input_csv = "data/support_tickets.csv"
print(f"Loading {input_csv}...")
try:
    df = pd.read_csv(input_csv)
except FileNotFoundError:
    print(f"Error: Could not find '{input_csv}'. Make sure it is in the data folder!")
    exit()

statuses, product_areas, responses, justifications, request_types = [], [], [], [], []

with open("log.txt", "w", encoding="utf-8") as log_file:
    log_file.write("Results Log\n\n")

    for index, row in df.iterrows():
        row_dict = {str(k).lower(): str(v) for k, v in row.items()}
        issue = row_dict.get('issue', '')
        subject = row_dict.get('subject', '')
        company = row_dict.get('company', 'None')
        if issue.lower() == "nan": issue = ""
        if subject.lower() == "nan": subject = ""
        if company.lower() == "nan": company = "None"
        print(f"Processing ticket {index + 1}/{len(df)} [{company}]...")
        time.sleep(3)
        search_query = f"Company: {company}. Subject: {subject}. Issue: {issue}"
        results = collection.query(query_texts=[search_query], n_results=3)
        retrieved_context = "\n\n".join(results['documents'][0]) if results['documents'] else "No context found."
        try:
            completion = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": SYSTEM_INSTRUCTION},
                    {"role": "user", "content": f"COMPANY: {company}\nTICKET SUBJECT: {subject}\nTICKET BODY: {issue}\n\nSUPPORT CONTEXT FROM DATABASE:\n{retrieved_context}"}
                ],
                response_format={"type": "json_object"},
                temperature=0.0 
            )
            
            raw_response = completion.choices[0].message.content
            result_dict = json.loads(raw_response)
            
            if isinstance(result_dict, list):
                if len(result_dict) > 0:
                    result_dict = result_dict[0]
                else:
                    result_dict = {}

            statuses.append(result_dict.get("status", "escalated"))
            product_areas.append(result_dict.get("product_area", "Unknown"))
            responses.append(result_dict.get("response", "Escalated to human support."))
            justifications.append(result_dict.get("justification", "Parsed successfully."))
            request_types.append(result_dict.get("request_type", "product_issue"))
            log_file.write(f"Ticket #{index + 1} - {company}\n Output: {raw_response}\n\n")

        except Exception as e:
            print(f"Error on ticket {index + 1}: {e}")
            statuses.append("escalated")
            product_areas.append("System Error")
            responses.append("An error occurred during AI processing.")
            justifications.append(str(e))
            request_types.append("invalid")

df['status'] = statuses
df['product_area'] = product_areas
df['response'] = responses
df['justification'] = justifications
df['request_type'] = request_types
df.to_csv("output.csv", index=False)
