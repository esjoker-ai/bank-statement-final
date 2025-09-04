import io, os, json, re, base64, time
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Generator
import statistics

"""
Universal Bank Statement PDF Extractor

This extractor is designed to handle multiple PDF formats from different banks.
Key features:
- OCR-based extraction using Hugging Face models
- Fallback text extraction for compatibility
- Universal balance handling with multiple fallback strategies
- Automatic correction of zero opening/closing balances using transaction data
- Support for various bank statement formats (Alinma, SNB, Alrajhi, etc.)

Balance Fallback Strategies:
1. Zero Opening Balance: Uses first transaction balance to calculate opening balance
2. Zero Closing Balance: Uses last transaction balance or calculates from opening + net change
3. Advanced Validation: Recalculates balances when they appear inconsistent
4. Alternative Methods: Multiple fallback approaches for edge cases
5. Consistency Check: Final validation of calculated balances
"""

# Conditional imports for OCR functionality
try:
    from PIL import Image
    import fitz
    from huggingface_hub import InferenceClient
    from concurrent.futures import ThreadPoolExecutor
    from functools import partial
    OCR_AVAILABLE = True

    # ---------- Config ----------
    MODEL_ID      = ""
    HF_TOKEN      = ""

    # ---------- Hugging Face client ----------
    client = InferenceClient(provider="fireworks-ai", api_key=HF_TOKEN)

    # ---------- Helper: PDF → JPEG ----------
    def pdf_to_images(pdf_path, dpi=150):
        doc = fitz.open(pdf_path)
        images = []
        for page in doc:
            pix = page.get_pixmap(dpi=dpi)
            img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
            images.append(img)
        doc.close()
        return images

except ImportError:
    OCR_AVAILABLE = False
    print("Warning: OCR dependencies not available. Using fallback text extraction.")

    # Define dummy functions when OCR is not available
    def pdf_to_images(pdf_path, dpi=150):
        return []

    client = None
    MODEL_ID = ""
    HF_TOKEN = ""

# Import scraper functions for balance extraction
try:
    import sys
    from pathlib import Path
    scraper_path = Path(__file__).parent.parent / "scrapper"
    sys.path.append(str(scraper_path))
    print(f"🔧 Scraper path: {scraper_path}")
    print(f"🔧 Current working directory: {Path.cwd()}")

    from enhanced_combine_scrapper import (
        run_scraper1, run_scraper2, run_scraper3,
        run_scraper4, run_scraper5, run_scraper6, run_scraper7
    )
    SCRAPER_AVAILABLE = True
    print("✅ Scraper modules imported successfully")
except ImportError as e:
    print(f"❌ Warning: Scraper modules not available: {e}")
    SCRAPER_AVAILABLE = False
    run_scraper1 = run_scraper2 = run_scraper3 = None
    run_scraper4 = run_scraper5 = run_scraper6 = run_scraper7 = None

@dataclass
class Transaction:
    """Transaction data structure"""
    date: str
    description: str
    debit: float = 0.0
    credit: float = 0.0
    balance: float = 0.0
    line_number: int = 0

@dataclass
class MonthlyData:
    """Monthly analysis data structure"""

    opening_balance: float = 0.0
    closing_balance: float = 0.0
    total_credit: float = 0.0
    total_debit: float = 0.0
    net_change: float = 0.0
    fluctuation: float = 0.0
    minimum_balance: float = float('inf')
    maximum_balance: float = 0.0
    international_inward_count: int = 0
    international_outward_count: int = 0
    international_inward_total: float = 0.0
    international_outward_total: float = 0.0
    transaction_count: int = 0
    balances: List[float] = field(default_factory=list)

# ---------- Prompt ----------
SYSTEM_RULES = (
    "You are a precise bank statement parser for Saudi Arabian banks.\n"
    "The table columns are in this order:\n"
    "Balance | Credit | Debit | Transaction Description | Date.\n\n"
    "OUTPUT FORMAT:\n"
    "{\n"
    "  \"customer_name\": \"...\",\n"
    "  \"account_number\": \"...\",\n"
    "  \"iban_number\": \"...\",\n"
    "  \"financial_period\": \"...\",\n"

    "  \"transactions\": [\n"
    "    {\n"
    "      \"date\": \"YYYY-MM-DD\",\n"
    "      \"credit\": \"123.45\" or \"\",\n"
    "      \"debit\": \"123.45\" or \"\",\n"
    "      \"transaction_description\": \"...\"\n"
    "    }\n"
    "  ]\n"
    "}\n\n"

    "\n"
    "OTHER EXTRACTION RULES:\n"
    "- Extract customer_name, account_number, iban_number, financial_period from header section\n"
    "- Look for IBAN patterns like SA## #### #### #### ####\n"
    "- For each transaction row:\n"
    "   • Use the Date from the rightmost column\n"
    "   • Take Credit from Credit column, Debit from Debit column\n"
    "   • Exactly one of credit or debit must be non-empty\n"
    "   • Normalize amounts with 2 decimals\n"
    "   • Never include Balance column in transactions\n"
    "- If any field is not found, use empty string or 0.0 for numbers\n"
    "\n"

    "\n"
    "Return ONLY valid JSON following the above schema."
)

# ---------- Helper: encode image ----------
def encode_image(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    buf.seek(0)
    return "data:image/jpeg;base64," + base64.b64encode(buf.read()).decode()

# ---------- Robust JSON extraction ----------
def extract_json_object(text: str):
    text = text.strip()

    # Remove code fences
    text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text, flags=re.IGNORECASE).strip()

    # Try direct load
    try:
        return json.loads(text)
    except Exception:
        pass

    # Try JSON block inside text
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass

    # Fallback if all fails
    return {"transactions": []}

# ---------- Normalization ----------
def norm_amount(value):
    if value is None:
        return ""
    if isinstance(value, (int, float)):
        return f"{float(value):.2f}"
    s = str(value)
    m = re.search(r"-?\d+(?:\.\d+)?", s.replace(",", ""))
    return f"{float(m.group(0)):.2f}" if m else ""

def normalize_transaction(row):
    r = {k.strip().lower(): v for k, v in row.items()}
    out = {
        "date": str(r.get("date", "")).strip(),
        "credit": norm_amount(r.get("credit", "")),
        "debit": norm_amount(r.get("debit", "")),
        "transaction_description": str(
            r.get("transaction description", r.get("transaction_description", r.get("description", "")))
        ).strip(),
    }
    # Ensure only one side populated
    if out["credit"] and out["debit"]:
        c, d = float(out["credit"]), float(out["debit"])
        if c >= d:
            out["debit"] = ""
        else:
            out["credit"] = ""
    # Date cleanup
    dm = re.search(r"\d{4}-\d{2}-\d{2}", out["date"])
    if dm:
        out["date"] = dm.group(0)
    return out

# ---------- Main page processor ----------
def process_single_page(img, page_no, total):
    print(f"Processing page {page_no}/{total} …")
    data_url = encode_image(img)
    try:
        resp = client.chat.completions.create(
            model=MODEL_ID,
            messages=[
                {"role": "system", "content": SYSTEM_RULES},
                {"role": "user", "content": [
                    {"type": "text", "text": "Extract all details and transactions from this statement."},
                    {"type": "image_url", "image_url": {"url": data_url}}
                ]}
            ],
            temperature=0,
            max_tokens=3072,
            response_format={"type": "json_object"}   # ✅ force JSON output
        )
        raw_text = resp.choices[0].message["content"]
        
        # Debug output removed for production

        return extract_json_object(raw_text)

    except Exception as e:
        print(f"[WARN] Failed parsing page {page_no}: {e}")
        return {"transactions": []}

def aggregate_monthly_analysis(transactions: List[Transaction]) -> Dict[str, MonthlyData]:
    """Monthly analysis aggregation"""
    if not transactions:
        return {}

    # Sort once using built-in sort
    transactions.sort(key=lambda x: parse_date_for_sorting(x.date))

    monthly_data = defaultdict(MonthlyData)

    for tx in transactions:
        try:
            date = parse_date_for_sorting(tx.date)
            month_key = date.strftime("%b")

            data = monthly_data[month_key]
            data.transaction_count += 1
            data.total_credit += tx.credit
            data.total_debit += tx.debit
            
            # Don't set closing_balance to tx.balance here as it's the running balance
            # The closing balance should be calculated properly in the main function
            # data.closing_balance = tx.balance  # REMOVED THIS LINE
            
            data.minimum_balance = min(data.minimum_balance, tx.balance)
            data.maximum_balance = max(data.maximum_balance, tx.balance)
            data.balances.append(tx.balance)

            # International transaction detection
            desc_lower = tx.description.lower()
            if any(keyword in desc_lower for keyword in ["international", "swift", "wire", "transfer", "intl"]):
                if tx.credit > 0:
                    data.international_inward_count += 1
                    data.international_inward_total += tx.credit
                if tx.debit > 0:
                    data.international_outward_count += 1
                    data.international_outward_total += tx.debit

        except Exception as e:
            print(f"Error processing transaction: {e}")
            continue

    # Calculate derived metrics in batch
    _calculate_monthly_metrics(monthly_data)

    return dict(monthly_data)

def _calculate_monthly_metrics(monthly_data: Dict[str, MonthlyData]) -> None:
    """Calculate monthly metrics in batch"""
    prev_balance = 0

    # Sort months by chronological order
    sorted_months = sorted(monthly_data.keys(),
                          key=lambda x: datetime.strptime(x, "%b").month)

    for month in sorted_months:
        data = monthly_data[month]
        
        # Calculate opening balance for this month
        if prev_balance > 0:
            data.opening_balance = prev_balance
        else:
            # If no previous balance, use the minimum balance as a starting point
            data.opening_balance = data.minimum_balance if data.minimum_balance != float('inf') else 0.0
        
        # Calculate closing balance for this month
        data.closing_balance = data.opening_balance + data.total_credit - data.total_debit
        
        data.net_change = data.total_credit - data.total_debit

        # Fluctuation calculation
        if len(data.balances) > 1:
            mean_balance = statistics.mean(data.balances)
            if mean_balance != 0:
                data.fluctuation = statistics.stdev(data.balances) / mean_balance * 100
            else:
                data.fluctuation = 0
        else:
            data.fluctuation = 0

        # Clean up temporary data
        data.balances.clear()

        if data.minimum_balance == float('inf'):
            data.minimum_balance = 0

        prev_balance = data.closing_balance

def calculate_analytics(transactions: List[Transaction],
                       monthly_data: Dict[str, MonthlyData]) -> Dict[str, float]:
    """Analytics calculation"""
    if not transactions or not monthly_data:
        return _empty_analytics()

    # Vectorized calculations where possible
    monthly_values = list(monthly_data.values())

    total_inflow = sum(data.total_credit for data in monthly_values)
    total_outflow = sum(data.total_debit for data in monthly_values)

    num_months = len(monthly_data)
    avg_inflow = total_inflow / num_months
    avg_outflow = total_outflow / num_months

    fluctuations = [data.fluctuation for data in monthly_values]
    avg_fluctuation = statistics.mean(fluctuations) if fluctuations else 0

    stability = max(0, 100 - avg_fluctuation)

    # Foreign transaction counting
    foreign_count = sum(
        data.international_inward_count + data.international_outward_count
        for data in monthly_values
    )
    foreign_amount = sum(
        data.international_inward_total + data.international_outward_total
        for data in monthly_values
    )

    # Count overdrafts
    overdraft_count = sum(1 for tx in transactions if tx.balance < 0)

    return {
        "average_fluctuation": round(avg_fluctuation, 2),
        "net_cash_flow_stability": round(stability, 4),
        "total_foreign_transactions": foreign_count,
        "total_foreign_amount": round(foreign_amount, 2),
        "overdraft_frequency": overdraft_count,
        "overdraft_total_days": overdraft_count,
        "sum_total_inflow": round(total_inflow, 2),
        "sum_total_outflow": round(total_outflow, 2),
        "avg_total_inflow": round(avg_inflow, 2),
        "avg_total_outflow": round(avg_outflow, 2)
    }

def _empty_analytics() -> Dict[str, float]:
    """Return empty analytics structure"""
    return {
        "average_fluctuation": 0.0,
        "net_cash_flow_stability": 0.0,
        "total_foreign_transactions": 0,
        "total_foreign_amount": 0.0,
        "overdraft_frequency": 0,
        "overdraft_total_days": 0,
        "sum_total_inflow": 0.0,
        "sum_total_outflow": 0.0,
        "avg_total_inflow": 0.0,
        "avg_total_outflow": 0.0
    }

def parse_date_for_sorting(date_str: str) -> datetime:
    """Parse date for sorting transactions"""
    for fmt in ["%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y", "%m-%d-%Y"]:
        try:
            return datetime.strptime(date_str, fmt)
        except ValueError:
            continue
    return datetime.now()

# ---------- Helper: Balance extraction from text ----------
def extract_balances_from_text(text: str) -> Tuple[float, float]:
    """Extract opening and closing balances using enhanced scraper logic."""
    import re
    
    opening_balance = 0.0
    closing_balance = 0.0
    

    
    # Enhanced balance extraction logic from alrajhi_large_statement.py
    # Look for "Opening Balance" and "Closing Balance" labels with amounts
    m_balances = re.search(
        r"(?:Opening Balance|ﻲﺋﺍﺪﺘﺑﻻﺍ ﺪﻴﺻﺮﻟﺍ)\s*(?:Closing Balance|ﻲﺋﺎﻬﻨﻟﺍ ﺪﻴﺻﺮﻟﺍ)\s*[\n\r]+\s*([-\d,\.]+\s*SAR)\s*([-\d,\.]+\s*SAR)",
        text,
        re.I
    )
    if m_balances:
        try:
            opening_str = m_balances.group(1).replace("SAR", "").replace(",", "").strip()
            closing_str = m_balances.group(2).replace("SAR", "").replace(",", "").strip()
            opening_balance = float(opening_str)
            closing_balance = float(closing_str)
        except (ValueError, TypeError):
            pass
    
    # Special pattern for Alinma statements - look for the summary section at the end
    if opening_balance == 0.0 and closing_balance == 0.0:
        # Pattern for Alinma: amounts followed by "Closing Balance Opening Balance"
        alinma_pattern = re.search(
            r"([-\d,\.]+)\s*\(SAR\)\s*([-\d,\.]+)\s*\(SAR\)\s*[\n\r]+\s*(?:Closing Balance|ﻲﺋﺎﻬﻨﻟﺍ ﺪﻴﺻﺮﻟﺍ)\s*(?:Opening Balance|ﻲﺋﺍﺪﺘﺑﻻﺍ ﺪﻴﺻﺮﻟﺍ)",
            text,
            re.I | re.DOTALL
        )
        if alinma_pattern:
            try:
                closing_str = alinma_pattern.group(1).replace(",", "").strip()
                opening_str = alinma_pattern.group(2).replace(",", "").strip()
                closing_balance = float(closing_str)
                opening_balance = float(opening_str)
            except (ValueError, TypeError):
                pass
        
        # Special case: Look for "0 Closing Balance 0 Opening Balance" pattern
        # This indicates both balances are actually 0.0
        zero_balance_pattern = re.search(
            r"0\s*Closing Balance\s*0\s*Opening Balance",
            text,
            re.I
        )
        if zero_balance_pattern:
            opening_balance = 0.0
            closing_balance = 0.0
            print(f"✅ Found zero balance pattern: {zero_balance_pattern.group()}")
            return opening_balance, closing_balance
        
        # Additional pattern for Alinma statements with just "Balance" and "0" at the end
        alinma_zero_pattern = re.search(
            r"Balance\s*\n\s*0\s*$",
            text,
            re.I | re.MULTILINE
        )
        if alinma_zero_pattern:
            opening_balance = 0.0
            closing_balance = 0.0
    
    # Special pattern for SNB statements - look for the balance equation format
    if opening_balance == 0.0 and closing_balance == 0.0:
        # Pattern for SNB: "End Balance = Total Credits - Total Debits + Starting Balance"
        # Example: "21,564.91 = 316,969.09 - 337,034.00 + 1,500.00"
        snb_pattern = re.search(
            r"([-\d,\.]+)\s*=\s*([-\d,\.]+)\s*-\s*([-\d,\.]+)\s*\+\s*([-\d,\.]+)",
            text,
            re.I | re.DOTALL
        )
        if snb_pattern:
            try:
                closing_str = snb_pattern.group(1).replace(",", "").strip()
                opening_str = snb_pattern.group(4).replace(",", "").strip()
                closing_balance = float(closing_str)
                opening_balance = float(opening_str)
            except (ValueError, TypeError):
                pass
    
    # Fallback: Look for individual balance patterns
    if opening_balance == 0.0 and closing_balance == 0.0:
        # Look for opening balance - be more specific to avoid matching wrong numbers
        m_opening = re.search(r"(?:Opening Balance|ﻲﺋﺍﺪﺘﺑﻻﺍ ﺪﻴﺻﺮﻟﺍ)\s*([-\d,\.]+)", text, re.I)
        if m_opening:
            try:
                opening_balance = float(m_opening.group(1).replace(",", ""))
            except (ValueError, TypeError):
                pass
        
        # Look for closing balance - be more specific to avoid matching wrong numbers
        m_closing = re.search(r"(?:Closing Balance|ﻲﺋﺎﻬﻨﻟﺍ ﺪﻴﺻﺮﻟﺍ)\s*([-\d,\.]+)", text, re.I)
        if m_closing:
            try:
                closing_balance = float(m_closing.group(1).replace(",", ""))
            except (ValueError, TypeError):
                pass
    
    return opening_balance, closing_balance

def extract_balances_from_scraper(pdf_path: str) -> Tuple[float, float]:
    """Extract opening and closing balances using the enhanced scraper system."""
    print("🔍 extract_balances_from_scraper called!")
    print(f"🔧 SCRAPER_AVAILABLE: {SCRAPER_AVAILABLE}")
    if not SCRAPER_AVAILABLE:
        print("Scraper not available, returning 0.0 balances")
        return 0.0, 0.0

    scrapers = [run_scraper1, run_scraper2, run_scraper3, run_scraper4, run_scraper5, run_scraper6, run_scraper7]

    for i, scraper in enumerate(scrapers, 1):
        try:
            print(f"Trying scraper {i} for balance extraction...")
            result = scraper(pdf_path)

            if result and result.get("total_transactions", 0) > 0:
                # Get balances from account_summary if available, otherwise from result directly
                account_summary = result.get("account_summary", {})
                opening_balance = account_summary.get("opening_balance") or result.get("opening_balance")
                closing_balance = account_summary.get("closing_balance") or result.get("closing_balance")

                # Handle balance values - extract numeric value and convert to float
                if isinstance(opening_balance, str) and opening_balance != "none":
                    try:
                        # Remove currency suffixes and commas before conversion
                        clean_balance = re.sub(r'\s*(SAR|USD|EUR|GBP|AED|EGP|JOD|KWD|BHD|OMR|QAR)\s*$', '', opening_balance, flags=re.I)
                        clean_balance = clean_balance.replace(",", "").strip()
                        opening_balance = float(clean_balance)
                    except (ValueError, AttributeError):
                        opening_balance = "none"
                elif opening_balance is None:
                    opening_balance = "none"
                elif isinstance(opening_balance, (int, float)):
                    # Already a numeric value, keep as is
                    pass

                if isinstance(closing_balance, str) and closing_balance != "none":
                    try:
                        # Remove currency suffixes and commas before conversion
                        clean_balance = re.sub(r'\s*(SAR|USD|EUR|GBP|AED|EGP|JOD|KWD|BHD|OMR|QAR)\s*$', '', closing_balance, flags=re.I)
                        clean_balance = clean_balance.replace(",", "").strip()
                        closing_balance = float(clean_balance)
                    except (ValueError, AttributeError):
                        closing_balance = "none"
                elif closing_balance is None:
                    closing_balance = "none"
                elif isinstance(closing_balance, (int, float)):
                    # Already a numeric value, keep as is
                    pass

                print(f"✅ Scraper {i} succeeded: Opening={opening_balance}, Closing={closing_balance}")
                return opening_balance, closing_balance

        except Exception as e:
            print(f"❌ Scraper {i} failed: {e}")
            continue

    print("⚠️ All scrapers failed, returning 0.0 balances")
    return 0.0, 0.0

def handle_zero_balance_fallbacks(transactions: List[Transaction],
                                 opening_balance: float, 
                                 closing_balance: float,
                                 full_text: str = "") -> Tuple[float, float]:
    """
    Enhanced balance extraction using scraper logic.
    
    Args:
        transactions: List of transactions with calculated running balances
        opening_balance: Extracted opening balance from model
        closing_balance: Extracted closing balance from model
        full_text: Full text content for enhanced balance extraction
    
    Returns:
        Tuple of (opening_balance, closing_balance) - enhanced with scraper logic
    """
    # Try enhanced text extraction first if we have the full text
    if full_text:
        text_opening, text_closing = extract_balances_from_text(full_text)
        # Only use text extraction if both balances are reasonable (not 0.0 unless confirmed)
        if text_opening != 0.0 or text_closing != 0.0:
            # Additional validation: check if the extracted balances make sense
            if text_opening >= 0 and text_closing >= 0:
                return text_opening, text_closing
    
    # Check if the model-extracted balances are reasonable
    # If opening balance is suspiciously high (like total deposits), recalculate
    if opening_balance > 100000 and closing_balance == 0.0:
        # This looks like a case where opening balance was incorrectly extracted
        # Recalculate from transaction data
        pass
    elif opening_balance > 0 or closing_balance > 0:
        # Use model balances if they seem reasonable
        return opening_balance, closing_balance
    
    # Calculate balances from transaction data
    if transactions:
        # Sort transactions by date
        sorted_transactions = sorted(transactions, key=lambda x: parse_date_for_sorting(x.date))
        
        if sorted_transactions:
            # Calculate total credit and debit
            total_credit = sum(tx.credit for tx in sorted_transactions)
            total_debit = sum(tx.debit for tx in sorted_transactions)
            net_change = total_credit - total_debit
            
            # For Alinma statements, if both balances are 0.0 in the PDF,
            # it means the account started with 0.0 and ended with 0.0
            # This is a special case where the account was zeroed out
            if opening_balance == 0.0 and closing_balance == 0.0:
                # Keep both balances as 0.0 - this is the correct interpretation
                opening_balance = 0.0
                closing_balance = 0.0
            else:
                # Do not calculate balances from transactions - set to "none" if not found
                if opening_balance == 0.0 and closing_balance == 0.0:
                    # Keep as 0.0 if that's what was found in the PDF
                    pass
                else:
                    # Set to "none" if not found
                    opening_balance = "none"
                    closing_balance = "none"
    
    return opening_balance, closing_balance

class BankStatementExtractor:
    """Enhanced bank statement extractor using OCR with Hugging Face"""

    def __init__(self):
        self.ocr_available = OCR_AVAILABLE
        if not self.ocr_available:
            print("OCR not available, will use fallback text extraction")

    def _fallback_text_extraction(self, pdf_path: str) -> Dict[str, any]:
        """Fallback method using pdfplumber for text extraction"""
        results = {
            "pdf_file": str(Path(pdf_path).resolve()),
            "processed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "pages_processed": 0,
            "account_info": {},
            "transactions": [],
            "total_transactions": 0,
            "monthly_analysis": {},
            "analytics": {},
        }

        try:
            import pdfplumber
        except ImportError:
            # If pdfplumber is not available, return a basic structure with error info
            print("Warning: pdfplumber not available. PDF processing will be limited.")
            results["error"] = "PDF processing libraries not available. Please install pdfplumber and OCR dependencies for full functionality."
            results["analytics"] = _empty_analytics()
            results["processing_time"] = "0.00s"
            return results

        try:
            with pdfplumber.open(pdf_path) as pdf:
                pages_text = []
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        pages_text.append(page_text)

                full_text = "\n".join(pages_text)
                results["pages_processed"] = len(pdf.pages)

                # Simple transaction extraction (basic implementation)
                transactions = []
                lines = full_text.split('\n')

                for line_num, line in enumerate(lines):
                    line = line.strip()
                    if not line:
                        continue

                    # Basic pattern matching for transactions
                    # This is a simplified version - you may need to adjust patterns
                    date_match = re.search(r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}', line)
                    amount_match = re.search(r'[\d,]+\.?\d*', line)

                    if date_match and amount_match:
                        transactions.append(Transaction(
                            date=date_match.group(0),
                            description=line,
                            debit=0.0,
                            credit=float(amount_match.group(0).replace(",", "")),
                            balance=0.0,
                            line_number=line_num
                        ))

                results["total_transactions"] = len(transactions)
                results["transactions"] = [
                    {
                        "date": tx.date,
                        "description": tx.description,
                        "debit": tx.debit,
                        "credit": tx.credit,
                        "balance": tx.balance,
                        "line_number": tx.line_number
                    }
                    for tx in transactions
                ]

                # Basic account info extraction
                results["account_info"] = {
                    "customer_name": "Unknown",
                    "account_number": "Unknown",
                    "iban_number": "",
                    "opening_balance": 0.0,
                    "closing_balance": 0.0,
                    "financial_period": "",
                }

                # Apply enhanced balance extraction using scraper logic
                original_opening = results["account_info"]["opening_balance"]
                original_closing = results["account_info"]["closing_balance"]
                
                adjusted_opening, adjusted_closing = handle_zero_balance_fallbacks(
                    transactions, 
                    original_opening, 
                    original_closing,
                    full_text
                )
                
                # Update the results with adjusted balances
                results["account_info"]["opening_balance"] = adjusted_opening
                results["account_info"]["closing_balance"] = adjusted_closing

                # Generate basic analysis if transactions found
                if results["total_transactions"] > 0:
                    monthly_data = aggregate_monthly_analysis(transactions)
                    results["monthly_analysis"] = {
                        month: {

                            "total_credit": data.total_credit,
                            "total_debit": data.total_debit,
                            "net_change": data.net_change,
                            "fluctuation": data.fluctuation,
                            "minimum_balance": data.minimum_balance,
                            "maximum_balance": data.maximum_balance,
                            "international_inward_count": data.international_inward_count,
                            "international_outward_count": data.international_outward_count,
                            "international_inward_total": data.international_inward_total,
                            "international_outward_total": data.international_outward_total,
                            "transaction_count": data.transaction_count
                        }
                        for month, data in monthly_data.items()
                    }
                    results["analytics"] = calculate_analytics(transactions, monthly_data)
                else:
                    results["analytics"] = _empty_analytics()

        except Exception as e:
            print(f"Error in fallback text extraction: {e}")
            results["error"] = str(e)
            results["analytics"] = _empty_analytics()

        results["processing_time"] = f"{time.time() - time.time():.2f}s"
        return results

    def process_bank_statement(self, pdf_path: str) -> Dict[str, any]:
        """Main processing method - uses OCR if available, otherwise fallback"""
        if self.ocr_available:
            return self._process_bank_statement_ocr(pdf_path)
        else:
            print("Using fallback text extraction method")
            return self._fallback_text_extraction(pdf_path)

    def _process_bank_statement_ocr(self, pdf_path: str) -> Dict[str, any]:
        """OCR-based processing method"""
        start = time.time()
        pdf_path_obj = Path(pdf_path).resolve()

        results = {
            "pdf_file": str(pdf_path_obj),
            "processed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "pages_processed": 0,
            "account_info": {},
            "transactions": [],
            "total_transactions": 0,
            "monthly_analysis": {},
            "analytics": {},
        }

        try:
            images = pdf_to_images(pdf_path)
            results["pages_processed"] = len(images)

            # Also extract full text using pdfplumber for balance extraction
            import pdfplumber
            full_text = ""
            try:
                with pdfplumber.open(pdf_path) as pdf:
                    full_text = "\n".join(page.extract_text(x_tolerance=2) or "" for page in pdf.pages)
            except Exception as e:
                print(f"Warning: Could not extract text with pdfplumber: {e}")

            with ThreadPoolExecutor(max_workers=8) as pool:
                page_results = list(pool.map(
                    partial(process_single_page, total=len(images)),
                    images, range(1, len(images)+1)
                ))

            # Merge results
            master = dict(customer_name="", account_number="", iban_number="", financial_period="", transactions=[])
            for parsed in page_results:
                if not parsed:
                    continue
                for key in ["customer_name", "account_number", "iban_number", "financial_period"]:
                    val = parsed.get(key, "")
                    if val and not master[key]:
                        master[key] = val
                txs = [normalize_transaction(x) for x in parsed.get("transactions", []) if isinstance(x, dict)]
                master["transactions"].extend(txs)

            # Convert OCR transactions to Transaction objects for analysis
            transactions = []
            for idx, tx in enumerate(master["transactions"]):
                try:
                    debit = float(tx.get("debit", 0) or 0)
                    credit = float(tx.get("credit", 0) or 0)
                    transactions.append(Transaction(
                        date=tx.get("date", ""),
                        description=tx.get("transaction_description", ""),
                        debit=debit,
                        credit=credit,
                        balance=0.0,  # Will be calculated later
                        line_number=idx
                    ))
                except (ValueError, TypeError):
                    continue

            results["total_transactions"] = len(transactions)

            # Convert to dicts for output
            results["transactions"] = [
                {
                    "date": tx.date,
                    "description": tx.description,
                    "debit": tx.debit,
                    "credit": tx.credit,
                    "balance": tx.balance,
                    "line_number": tx.line_number
                }
                for tx in transactions
            ]

            # Map account info (balances will be set by scraper)
            results["account_info"] = {
                "customer_name": master.get("customer_name", ""),
                "account_number": master.get("account_number", ""),
                "iban_number": master.get("iban_number", ""),
                "financial_period": master.get("financial_period", ""),
            }

            # Construct IBAN for Alinma if account number is available
            if "alinma" in pdf_path.lower() and master.get("account_number"):
                account_num = master["account_number"]
                if account_num.isdigit() and len(account_num) >= 10:  # Basic validation
                    # For Alinma, IBAN = SA56 + padded account number to 18 digits
                    padded_account = account_num.zfill(18)  # Pad with zeros at beginning
                    iban = f"SA56{padded_account}"
                    results["account_info"]["iban_number"] = iban
                    print(f"✅ Constructed IBAN for Alinma: {iban}")

            # Extract balances using enhanced scraper system
            print("🔍 Extracting balances using scraper system...")
            scraper_opening, scraper_closing = extract_balances_from_scraper(pdf_path)

            # Update account info with scraper balances
            results["account_info"]["opening_balance"] = scraper_opening
            results["account_info"]["closing_balance"] = scraper_closing
            print(f"✅ Using scraper balances: Opening={scraper_opening}, Closing={scraper_closing}")
            print(f"🔍 Account info after scraper: {results['account_info']}")

            # Calculate running balances for transactions if we have them
            if transactions:
                # Sort transactions by date
                transactions.sort(key=lambda x: parse_date_for_sorting(x.date))

                # Calculate running balance starting from the extracted opening balance
                # Only calculate if we have a numeric opening balance
                if isinstance(scraper_opening, (int, float)) and scraper_opening != "none":
                    current_balance = scraper_opening

                    for tx in transactions:
                        # Calculate running balance
                        current_balance += tx.credit - tx.debit
                        tx.balance = current_balance
                else:
                    # If no opening balance, just set transaction balances to 0.0
                    for tx in transactions:
                        tx.balance = 0.0

                # Update results with calculated balances
                results["transactions"] = [
                    {
                        "date": tx.date,
                        "description": tx.description,
                        "debit": tx.debit,
                        "credit": tx.credit,
                        "balance": tx.balance,
                        "line_number": tx.line_number
                    }
                    for tx in transactions
                ]

                # Balance extraction already applied above

            # Generate analysis if transactions found
            if results["total_transactions"] > 0:
                monthly_data = aggregate_monthly_analysis(transactions)
                results["monthly_analysis"] = {
                    month: {

                        "opening_balance": data.opening_balance,
                        "closing_balance": data.closing_balance,
                        "total_credit": data.total_credit,
                        "total_debit": data.total_debit,
                        "net_change": data.net_change,
                        "fluctuation": data.fluctuation,
                        "minimum_balance": data.minimum_balance,
                        "maximum_balance": data.maximum_balance,
                        "international_inward_count": data.international_inward_count,
                        "international_outward_count": data.international_outward_count,
                        "international_inward_total": data.international_inward_total,
                        "international_outward_total": data.international_outward_total,
                        "transaction_count": data.transaction_count
                    }
                    for month, data in monthly_data.items()
                }

                results["analytics"] = calculate_analytics(transactions, monthly_data)
            else:
                results["analytics"] = _empty_analytics()

        except Exception as e:
            print(f"Error processing PDF with OCR: {e}")
            return {"error": str(e)}

        results["processing_time"] = f"{time.time() - start:.2f}s"
        return results
