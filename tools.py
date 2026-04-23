"""
tools.py
--------
Mock tool functions for the AutoStream agent.
In production, mock_lead_capture would call a real CRM API (e.g. HubSpot, Salesforce).
"""

import re
from datetime import datetime


def mock_lead_capture(name: str, email: str, platform: str) -> dict:
    """
    Simulates saving a qualified lead to a CRM system.
    
    In production this would:
    - POST to HubSpot / Salesforce / Pipedrive API
    - Send a welcome email via SendGrid
    - Notify the sales team on Slack
    
    Args:
        name: Full name of the lead
        email: Email address of the lead
        platform: Creator platform (YouTube, Instagram, TikTok, etc.)
    
    Returns:
        dict with status and confirmation details
    """
    # Validate inputs before "saving"
    if not name or not email or not platform:
        return {
            "status": "error",
            "message": "All three fields (name, email, platform) are required."
        }

    # Basic email format check
    email_pattern = r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$"
    if not re.match(email_pattern, email):
        return {
            "status": "error",
            "message": f"Invalid email format: {email}"
        }

    # Simulate the CRM save
    lead_id = f"LEAD-{datetime.now().strftime('%Y%m%d%H%M%S')}"

    print("\n" + "="*55)
    print("   ✅  LEAD CAPTURED SUCCESSFULLY")
    print("="*55)
    print(f"   Lead ID   : {lead_id}")
    print(f"   Name      : {name}")
    print(f"   Email     : {email}")
    print(f"   Platform  : {platform}")
    print(f"   Timestamp : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*55 + "\n")

    return {
        "status": "success",
        "lead_id": lead_id,
        "name": name,
        "email": email,
        "platform": platform,
        "message": f"Lead captured successfully! ID: {lead_id}"
    }
