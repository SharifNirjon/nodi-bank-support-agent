"""Mock core-banking API. These functions trust the caller: access rules live in graph.py."""

import uuid

MOCK_OTP = "482916"

ACCOUNTS = {
    "1234567890": {"holder": "Rahim Uddin", "balance": 45250.75, "status": "active", "card_last4": "4521", "card_status": "active"},
    "2233445566": {"holder": "Fatema Begum", "balance": 120000.00, "status": "active", "card_last4": "7788", "card_status": "blocked"},
    "9988776655": {"holder": "Tanvir Ahmed", "balance": 3410.00, "status": "dormant", "card_last4": "1093", "card_status": "active"},
}


def verify_customer(account_id: str, otp: str) -> dict:
    return {"verified": account_id in ACCOUNTS and otp == MOCK_OTP}


def get_account_balance(account_id: str) -> dict:
    account = ACCOUNTS[account_id]
    return {
        "account_id": account_id,
        "currency": "BDT",
        "available_balance": account["balance"],
        "status": account["status"],
    }


def get_card_status(account_id: str) -> dict:
    account = ACCOUNTS[account_id]
    return {"card_last4": account["card_last4"], "status": account["card_status"]}


def block_card(account_id: str, reason: str) -> dict:
    account = ACCOUNTS[account_id]
    if account["card_status"] == "blocked":
        return {"success": False, "reference": ""}
    account["card_status"] = "blocked"
    account["block_reason"] = reason
    return {"success": True, "reference": f"BLK-{uuid.uuid4().hex[:8].upper()}"}
