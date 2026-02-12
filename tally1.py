import streamlit as st
import pandas as pd
from datetime import datetime, timedelta
import re
from PIL import Image
import cv2
import numpy as np
import pytesseract
import uuid
import json
import os

# --- Tesseract Configuration ---
tesseract_found = False
try:
    # Attempt to set the command path (primarily for Windows)
    pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    # Simple check: Try getting Tesseract version to see if the command works
    pytesseract.get_tesseract_version()
    tesseract_found = True
except Exception:
    # If setting the path fails or getting version fails, try without explicit path
    try:
        pytesseract.get_tesseract_version()
        tesseract_found = True
        st.info("Tesseract found in system PATH.")
    except Exception:
        st.warning("Tesseract command not found or configured correctly. OCR functionality may not work.")

st.set_page_config(
    page_title="Smart Accounts",
    page_icon="🧾",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROFILES_FILE = 'profiles.json'
JOURNALS_FILE = 'journals.json'
CUSTOM_ACCOUNTS_FILE = 'custom_accounts.json'
TRACKING_SEQ_FILE = 'tracking_sequences.json' # Added for sequence persistence

ACCOUNT_TYPES = {
    
    "Sales": "Income", "Service Revenue": "Income", "Interest Received": "Income",
    "Commission Received": "Income", "Rent Received": "Income", "Discount Received": "Income",
    
    "Purchases": "Expense", "Wages": "Expense", "Rent Paid": "Expense", "Salaries": "Expense",
    "Printing & Stationery": "Expense", "Advertising": "Expense", "Telephone Charges": "Expense",
    "Repairs & Maintenance": "Expense", "Discount Allowed": "Expense",
    
    "Cash": "Asset", "Bank": "Asset", "Debtors (Receivables)": "Asset", "Furniture": "Asset",
    "Machinery": "Asset", "Building": "Asset", "Input SGST": "Asset", "Input CGST": "Asset",
    "Petty Cash": "Asset", 
    
    "Creditors (Payables)": "Liability", "Bank Loan": "Liability", "SGST Payable": "Liability",
    "CGST Payable": "Liability", "Advance Received": "Liability", 
    
    "Owner's Investment": "Capital",
}

def load_data(file_path):
    
    if os.path.exists(file_path):
        with open(file_path, 'r') as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                
                st.error(f"Error reading {file_path}. Data might be corrupted. Starting with empty data.")
                if 'journals' in file_path or 'accounts' in file_path: return {}
                else: return [] 
    
    return {} if 'journals' in file_path or 'accounts' in file_path else []

def save_data(file_path, data):
    
    try:
        with open(file_path, 'w') as f:
            json.dump(data, f, indent=4)
    except Exception as e:
        st.error(f"Failed to save data to {file_path}: {e}")

def load_journals():
    
    journals_data = load_data(JOURNALS_FILE)
    journals_dfs = {}
    
    # --- Mandatory list of all columns for robust DataFrame creation ---
    ALL_COLUMNS = ["Date", "Account", "Description", "Type", "Debit", "Credit", "Qty", 
                   "Transaction ID", "Narration", "tracking_number", "payment_plan", 
                   "advance_amount", "party_name", "type", "customer", "used_advance", 
                   "advance_reference", "master_tracking", "credit_type", 
                   "product_received", "amount_paid", "balance_remaining", "invoice_sent", 
                   "invoice_type", "invoice_received", "invoice_total", "balance"] # Rule 6: Added new tracking columns
    
    if isinstance(journals_data, dict):
        for profile_id, transactions in journals_data.items():
            if transactions:
                try:
                    df = pd.DataFrame(transactions)
                    
                    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
                    
                    df.dropna(subset=['Date'], inplace=True)
                    
                    # --- ADDED: Ensure new columns exist for backward compatibility (Rule 6) ---
                    for col in ALL_COLUMNS:
                        if col not in df.columns:
                            df[col] = None
                    # --- END ADDED ---
                    
                    journals_dfs[profile_id] = df
                except Exception as e:
                    st.error(f"Error processing journal data for profile {profile_id}: {e}")
                    
                    journals_dfs[profile_id] = pd.DataFrame(columns=ALL_COLUMNS)
            else:
                 journals_dfs[profile_id] = pd.DataFrame(columns=ALL_COLUMNS)
    else:
        st.error(f"Unexpected data format in {JOURNALS_FILE}. Expected a dictionary.")
    return journals_dfs

def save_journals():
    
    journals_dict = {}
    for profile_id, df in st.session_state.get('journals', {}).items():
        if not df.empty:
            df_copy = df.copy()
            
            df_copy['Date'] = pd.to_datetime(df_copy['Date'], errors='coerce')
            df_copy.dropna(subset=['Date'], inplace=True) 
            df_copy['Date'] = df_copy['Date'].dt.strftime('%Y-%m-%d %H:%M:%S')
            
            # Ensure the new columns are saved if they exist
            cols_to_save = df_copy.columns.tolist()
            if 'product_received' not in cols_to_save: cols_to_save.append('product_received')
            if 'amount_paid' not in cols_to_save: cols_to_save.append('amount_paid')
            if 'balance_remaining' not in cols_to_save: cols_to_save.append('balance_remaining')
            if 'invoice_sent' not in cols_to_save: cols_to_save.append('invoice_sent')
            # Rule 6: Added new keys
            if 'invoice_type' not in cols_to_save: cols_to_save.append('invoice_type')
            if 'invoice_received' not in cols_to_save: cols_to_save.append('invoice_received')
            if 'invoice_total' not in cols_to_save: cols_to_save.append('invoice_total')
            if 'balance' not in cols_to_save: cols_to_save.append('balance')
            
            # Filter the copy to only include columns we care about (and potentially fill NaNs for the new columns)
            df_copy_filtered = df_copy.reindex(columns=cols_to_save).fillna({'product_received': False, 'amount_paid': 0.0, 'balance_remaining': 0.0, 'invoice_sent': False, 'invoice_total': 0.0, 'balance': 0.0, 'invoice_received': False})
            
            journals_dict[profile_id] = df_copy_filtered.to_dict('records')
        else:
            journals_dict[profile_id] = []
    save_data(JOURNALS_FILE, journals_dict)

def initialize_session_state():
    
    if 'profiles' not in st.session_state:
        st.session_state.profiles = load_data(PROFILES_FILE)
    if 'journals' not in st.session_state:
        st.session_state.journals = load_journals()
    if 'custom_accounts' not in st.session_state:
        st.session_state.custom_accounts = load_data(CUSTOM_ACCOUNTS_FILE)
    if 'edit_tx_id' not in st.session_state:
        st.session_state.edit_tx_id = None
    if 'active_profile_id' not in st.session_state: 
        st.session_state.active_profile_id = None
    if 'logged_in_profile_id' not in st.session_state: 
        st.session_state.logged_in_profile_id = None
    if 'transaction_message' not in st.session_state:
        st.session_state.transaction_message = None
    if 'processed_file_key' not in st.session_state:
        st.session_state.processed_file_key = None
    if 'guessed_transactions' not in st.session_state:
        st.session_state.guessed_transactions = []
    if 'last_invoice_text' not in st.session_state:
        st.session_state.last_invoice_text = None
    if 'last_invoice_filename' not in st.session_state:
        st.session_state.last_invoice_filename = None
        
    # --- ADDED LINE ---
    if 'last_invoice_summary' not in st.session_state:
        st.session_state.last_invoice_summary = None        
    # --- MODIFIED FOR NEW "ADD ITEM" LOGIC ---
    if 'invoice_items' not in st.session_state:
        st.session_state.invoice_items = [] # Start with an empty list    
    # Initialize keys for the "Add Item" inputs
    if 'new_item_desc' not in st.session_state:
        st.session_state.new_item_desc = ""
    if 'new_item_qty' not in st.session_state:
        st.session_state.new_item_qty = 1
    if 'new_item_rate' not in st.session_state:
        st.session_state.new_item_rate = 0.0
    
    # --- NEW: Forgot Password State ---
    if 'forgot_pass_mode' not in st.session_state:
        st.session_state.forgot_pass_mode = False
        
    # --- NEW: Tracking Number State ---
    if 'inv_tracking_val' not in st.session_state: st.session_state.inv_tracking_val = ""
    if 'pur_tracking_val' not in st.session_state: st.session_state.pur_tracking_val = ""

# --- ADDED CALLBACK FUNCTION ---
def add_item_callback():
    desc = st.session_state.new_item_desc
    qty = st.session_state.new_item_qty
    rate = st.session_state.new_item_rate
    
    if not desc or qty <= 0 or rate < 0: # Allow 0 rate
        st.warning("Please enter a valid item description and quantity.")
        return    
    amount = qty * rate
    st.session_state.invoice_items.append({
        "Description": desc,
        "Quantity": qty,
        "Rate": rate,
        "Amount": amount
    })
    # Clear inputs for the next item
    st.session_state.new_item_desc = ""
    st.session_state.new_item_qty = 1
    st.session_state.new_item_rate = 0.0

# --- NEW HELPER: Calculate Total Invoice Value ---
def calculate_invoice_total(journal_df, tx_id):
    tx_df = journal_df[journal_df['Transaction ID'] == tx_id]
    
    if tx_df.empty:
        return 0.0
        
    # 1. Find the main "income" or "expense" entry for the base amount
    is_sale = not tx_df[tx_df['Type'] == 'Income'].empty
    
    if is_sale:
        base_amount = tx_df[tx_df['Type'] == 'Income']['Credit'].sum()
        gst_sum = tx_df[tx_df['Account'].str.contains('SGST Payable|CGST Payable', na=False, regex=True)]['Credit'].sum()
        discount = tx_df[tx_df['Account'] == 'Discount Allowed']['Debit'].sum()
        # Total = Base - Discount + GST
        return base_amount - discount + gst_sum
    else: # Purchase / Expense
        base_amount = tx_df[tx_df['Type'] == 'Expense']['Debit'].sum()
        gst_sum = tx_df[tx_df['Account'].str.contains('Input SGST|Input CGST', na=False, regex=True)]['Debit'].sum()
        discount = tx_df[tx_df['Account'] == 'Discount Received']['Credit'].sum()
        # Total = Base + GST - Discount
        return base_amount + gst_sum - discount

# --- NEW HELPER: Generate EMI Schedule (Rule 1, 2, 4) ---
def generate_emi_schedule(total_due, installments, frequency, first_date, amount_override=None, advance_paid=0.0):
    
    if installments <= 0:
        return {"error": "Number of installments must be greater than zero."}
        
    net_due = total_due - advance_paid
    if net_due < 0:
        return {"error": "Net due amount is negative."}
    
    if amount_override is None or amount_override == 0.0:
        # Calculate base installment amount, rounding down to prevent overpayment in standard installments
        base_amount = net_due / installments
    else:
        base_amount = amount_override
    
    if base_amount <= 0:
        return {"error": "Calculated installment amount must be greater than zero."}

    schedule = []
    current_date = datetime.combine(first_date, datetime.min.time()) # Ensure it's datetime object
    
    total_scheduled = 0.0
    
    for i in range(1, installments + 1):
        
        # Calculate amount for the current installment (Rule 4: ensures last installment covers the remainder)
        if i == installments:
            installment_amount = round(net_due - total_scheduled, 2)
        else:
            installment_amount = round(base_amount, 2)
        
        # Calculate due date
        due_date = current_date
        
        if frequency == "Monthly":
            # Advance month by month, handling month end dates gracefully
            year = current_date.year
            month = current_date.month + 1 if current_date.month < 12 else 1
            year = year + 1 if month == 1 else year
            day = current_date.day # Keep original day of month if possible
            
            # If the original day is > 28, find the last day of the target month
            if current_date.day > 28:
                try:
                    due_date = due_date.replace(year=year, month=month)
                except ValueError:
                     # Go to the next month's 1st, then back one day
                     due_date = (datetime(year, month + 1, 1) - timedelta(days=1))
            else:
                due_date = due_date.replace(year=year, month=month)
            
            
        elif frequency == "Weekly":
            due_date += timedelta(weeks=1)
            
        # Update date for next installment
        current_date = due_date

        schedule.append({
            "due_date": due_date.strftime('%Y-%m-%d'),
            "amount": installment_amount,
            "paid": False,
            "paid_date": None,
            "payment_tracking": None
        })
        
        total_scheduled += installment_amount

    # Rule 4 Validation: Total scheduled must match net due
    if abs(total_scheduled - net_due) > 0.02: # Allow small float tolerance
        st.warning(f"EMI calculation failed validation. Scheduled: {total_scheduled:,.2f}, Net Due: {net_due:,.2f}")
        return {"error": "EMI schedule validation failed due to rounding discrepancy."}

    emi_plan = {
        "type": "EMI",
        "installments": installments,
        "frequency": frequency,
        "first_date": first_date.strftime('%Y-%m-%d'),
        "installment_amount": round(net_due / installments, 2), # Store average amount
        "remaining_balance": net_due,
        "paid_installments": 0,
        "schedule": schedule
    }
    return emi_plan

# --- UPDATED CALLBACK FOR MARKING BILL AS PAID (PARTIAL & EMI) (Rule 2, 3) ---
def mark_bill_paid_callback(original_tx_id, payment_method, amount_to_pay=None, is_installment=False, schedule_index=None):
    profile_id = st.session_state.logged_in_profile_id
    journal_df = st.session_state.journals.get(profile_id)

    if journal_df is None:
        st.error("Error: Journal not found.")
        return

    # 1. Get existing payment metadata from the invoice entry
    bill_entries = journal_df[journal_df['Transaction ID'] == original_tx_id]
    
    if bill_entries.empty:
        st.error("Bill not found.")
        return
        
    # Get current metadata (sanitized floats)
    invoice_total_raw = bill_entries['invoice_total'].iloc[0] if 'invoice_total' in bill_entries.columns and pd.notna(bill_entries['invoice_total'].iloc[0]) else calculate_invoice_total(journal_df, original_tx_id)
    current_paid_raw = bill_entries['amount_paid'].iloc[0] if 'amount_paid' in bill_entries.columns and pd.notna(bill_entries['amount_paid'].iloc[0]) else 0.0
    current_balance_raw = bill_entries['balance_remaining'].iloc[0] if 'balance_remaining' in bill_entries.columns and pd.notna(bill_entries['balance_remaining'].iloc[0]) else (invoice_total_raw - current_paid_raw)

    invoice_total = float(invoice_total_raw) if invoice_total_raw is not None else 0.0
    current_paid = float(current_paid_raw) if current_paid_raw is not None else 0.0
    current_balance = float(current_balance_raw) if current_balance_raw is not None else 0.0
    
    payment_plan_raw = bill_entries['payment_plan'].iloc[0] if 'payment_plan' in bill_entries.columns and pd.notna(bill_entries['payment_plan'].iloc[0]) else None
    payment_plan = json.loads(payment_plan_raw) if payment_plan_raw else None

    pay_val = amount_to_pay if amount_to_pay else 0
    
    # Rule 3 Validation: Do not allow payment to exceed balance
    new_balance_check = current_balance - pay_val
    if new_balance_check < -0.01: 
        st.error(f"Payment exceeds invoice balance. Remaining: ₹{current_balance:,.2f}") 
        return

    # --- Capital Protection Check (Rule 5) ---
    is_cash_payment = payment_method in ["Cash", "Bank"]
    
    is_sale = not bill_entries[bill_entries['Account'] == 'Debtors (Receivables)'].empty
    is_purchase = not bill_entries[bill_entries['Account'] == 'Creditors (Payables)'].empty

    if is_purchase and is_cash_payment: # Outflow payment by cash/bank
        cash_bal = get_account_balance(journal_df, payment_method, profile_id)
        if pay_val > cash_bal:
             st.error(f"Insufficient {payment_method} Balance (₹{cash_bal:,.2f}). Payment stopped.")
             return
    # --- End Capital Check ---
    
    idx = bill_entries.index[0]
    description = bill_entries.loc[idx, 'Description']
    master_tracking = bill_entries.loc[idx, 'tracking_number']
    
    payment_tx_id = str(uuid.uuid4())
    date = pd.to_datetime(datetime.now())
    
    # --- Rule 3: Update payment schedule if EMI ---
    if is_installment and payment_plan and schedule_index is not None:
        
        schedule = payment_plan['schedule']
        
        if 0 <= schedule_index < len(schedule):
            installment = schedule[schedule_index]
            
            if installment['paid']:
                 st.error("Installment already marked paid.")
                 return
                 
            # Rule 4 Validation: Check if payment value matches installment amount (for consistency)
            # Use the scheduled amount, not the passed amount, unless override is necessary
            scheduled_amount = float(installment['amount'])
            if abs(pay_val - scheduled_amount) > 0.01:
                 st.warning(f"Payment amount (₹{pay_val:,.2f}) does not match scheduled amount (₹{scheduled_amount:,.2f}). Recording manually input amount.")
                 # Continue using pay_val for cash impact, but record the scheduled amount for book-keeping clarity
                 pass

            # Update schedule entry
            installment['paid'] = True
            installment['paid_date'] = date.strftime('%Y-%m-%d')
            installment['payment_tracking'] = payment_tx_id
            
            payment_plan['paid_installments'] += 1
            
            # Use pay_val for the total paid update, as this is what hits cash/bank
            # The journal entry will be created with pay_val below.
        else:
            st.error("Invalid installment index.")
            return

    # --- Create Journal Entries (Rule 2) ---
    narr_text = f"Installment {schedule_index + 1}/{payment_plan['installments']}" if is_installment and payment_plan else "Payment"
    narration = f"{narr_text} for Ref: {original_tx_id} ({master_tracking}) - {description}"
    
    common_data = {
        'Date': date, 'Transaction ID': payment_tx_id, 'Narration': narration, 
        'Description': f"Payment for {original_tx_id}", 'Qty': None,
        'tracking_number': None, 
        'master_tracking': master_tracking, # Rule 2: Link to original invoice tracking number
        'credit_type': False # Real payment
    }
    
    new_entries = []
    
    if is_sale:
        # Receipt against Sales Invoice (Cr Debtors)
        new_entries.append({'Account': payment_method, 'Type': 'Asset', 'Debit': pay_val, 'Credit': 0, **common_data})
        new_entries.append({'Account': 'Debtors (Receivables)', 'Type': 'Asset', 'Debit': 0, 'Credit': pay_val, **common_data})
    elif is_purchase:
        # Rule 2: Payment against Purchase Invoice (Dr Creditors)
        new_entries.append({'Account': 'Creditors (Payables)', 'Type': 'Liability', 'Debit': pay_val, 'Credit': 0, **common_data})
        new_entries.append({'Account': payment_method, 'Type': 'Asset', 'Debit': 0, 'Credit': pay_val, **common_data})
    
    new_df = pd.DataFrame(new_entries)
    
    # Concatenate new entries first
    journal_df_updated = pd.concat([journal_df, new_df], ignore_index=True)
    
    # 2. Update metadata on all original invoice rows (Rule 2)
    new_paid = current_paid + pay_val
    new_balance = invoice_total - new_paid
    if new_balance < 0.01: # Check if fully paid (float tolerance)
        new_balance = 0.0
        
    # Apply updates across all rows of the original transaction
    journal_df_updated.loc[journal_df_updated['Transaction ID'] == original_tx_id, 'amount_paid'] = new_paid
    journal_df_updated.loc[journal_df_updated['Transaction ID'] == original_tx_id, 'balance_remaining'] = new_balance
    journal_df_updated.loc[journal_df_updated['Transaction ID'] == original_tx_id, 'balance'] = new_balance 
    
    # Update payment plan metadata if it exists (Rule 3)
    if payment_plan:
        # Need to ensure the entire nested structure is updated
        journal_df_updated.loc[journal_df_updated['Transaction ID'] == original_tx_id, 'payment_plan'] = json.dumps(payment_plan)
    
    st.session_state.journals[profile_id] = journal_df_updated # Update session state copy
    
    # 3. Save changes
    save_journals()
    st.session_state.transaction_message = f"Payment of ₹{pay_val:,.2f} recorded. New balance for Ref {master_tracking}: ₹{new_balance:,.2f}"
    
    if 'confirm_delete' in st.session_state:
        del st.session_state['confirm_delete']

def render_forgot_password_page(profile_id):
    st.title("🔐 Password Recovery")
    
    profile_data = next((p for p in st.session_state.profiles if p['id'] == profile_id), None)
    
    if not profile_data:
        st.error("Profile not found.")
        if st.button("Back"):
            st.session_state.forgot_pass_mode = False
            st.rerun()
        return

    st.info(f"Recovering password for profile: **{profile_data['name']}**")
    
    stored_email = profile_data.get('email', '').strip()
    
    if not stored_email:
         st.warning("This profile does not have an email address configured. Password cannot be recovered using this method.")
         if st.button("Back to Login"):
             st.session_state.forgot_pass_mode = False
             st.rerun()
         return

    # Step 1: Verification
    email_input = st.text_input("Enter registered Email ID associated with this profile:")
    
    if email_input:
        if email_input.strip().lower() == stored_email.lower():
            st.success("Identity Verified.")
            
            # Step 2: Reset
            with st.form("reset_password_form"):
                st.subheader("Set New Password")
                new_pass = st.text_input("New Password", type="password")
                confirm_pass = st.text_input("Confirm New Password", type="password")
                
                if st.form_submit_button("Reset Password"):
                    if new_pass != confirm_pass:
                        st.error("Passwords do not match.")
                    elif not new_pass:
                        st.error("Password cannot be empty.")
                    else:
                        # Update password
                        profile_data['password'] = new_pass
                        save_data(PROFILES_FILE, st.session_state.profiles)
                        st.success("Password reset successful! You can now login.")
                        st.session_state.forgot_pass_mode = False
                        st.rerun()
        else:
            if email_input: # Only show error if user typed something
                st.error("Email does not match our records.")
    
    st.markdown("---")
    if st.button("Cancel / Back to Login"):
        st.session_state.forgot_pass_mode = False
        st.rerun()

def main():
    
    initialize_session_state()
    
    if st.session_state.transaction_message:
        st.success(st.session_state.transaction_message)
        st.session_state.transaction_message = None 

    st.sidebar.title("Navigation")
    
    st.sidebar.header("Active Profile")
    profile_names = {prof['id']: prof['name'] for prof in st.session_state.profiles}
    profile_list = [None] + list(profile_names.keys())
    
    selected_profile_id = st.sidebar.selectbox(
        "Select a profile",
        options=profile_list,
        format_func=lambda x: profile_names.get(x, "Select a Profile"),
        key='active_profile_id' 
    )
    
    if 'temp_active_profile_id' not in st.session_state:
        st.session_state.temp_active_profile_id = None
    if selected_profile_id != st.session_state.temp_active_profile_id:
        st.session_state.logged_in_profile_id = None 
        st.session_state.temp_active_profile_id = selected_profile_id
        st.session_state.forgot_pass_mode = False # Reset forgot pass if profile changes
    
    needs_login = False
    profile_password = None
    if selected_profile_id:
        
        selected_profile_data = next((p for p in st.session_state.profiles if p['id'] == selected_profile_id), None)
        if selected_profile_data:
            profile_password = selected_profile_data.get('password')
            if profile_password and st.session_state.logged_in_profile_id != selected_profile_id:
                needs_login = True

    if needs_login:
        st.sidebar.warning("🔒 Password Required")
        password_input = st.sidebar.text_input("Enter Password", type="password", key="login_password_input")
        
        col_login_1, col_login_2 = st.sidebar.columns([1, 1.5])
        if col_login_1.button("Login"):
            if password_input == profile_password:
                st.session_state.logged_in_profile_id = selected_profile_id
                st.sidebar.success("Login successful!")
                st.rerun() 
            else:
                st.sidebar.error("Incorrect password.")
        
        # --- Added Forgot Password Button ---
        if col_login_2.button("Forgot Password?"):
            st.session_state.forgot_pass_mode = True
            st.rerun()

    elif selected_profile_id and not profile_password:
        
        st.session_state.logged_in_profile_id = selected_profile_id
    
    # --- Render Forgot Password Page if active ---
    if st.session_state.get('forgot_pass_mode') and selected_profile_id:
        render_forgot_password_page(selected_profile_id)
        return # Stop further execution to prevent main page loading
    
    page = st.sidebar.radio("Go to", ["Dashboard", "Billing", "Add Entry", "Financial Summary", "Detailed Reports", "Profiles", "Scan & Auto-Entry"])
    
    pages = {
        "Dashboard": render_dashboard,
        "Billing": render_sales_invoice_page,
        "Add Entry": render_add_transaction,
        "Financial Summary": render_financial_summary,
        "Detailed Reports": render_detailed_reports,
        "Profiles": render_profiles_page, 
        "Scan & Auto-Entry": render_scan_document
    }
    
    if page in ["Dashboard", "Billing", "Add Entry", "Financial Summary", "Detailed Reports", "Scan & Auto-Entry"]:
        if not selected_profile_id:
             st.warning("Please select a profile to continue.")
        elif needs_login:
             st.info("Please log in using the sidebar to access this page.")
        elif st.session_state.logged_in_profile_id == selected_profile_id:
             
             st.markdown(f"### Managing Profile: {profile_names[selected_profile_id]}")
             # Pass profile_names to pages that need it
             if page == "Billing":
                 render_sales_invoice_page(profile_names=profile_names)
             else:
                 pages[page]() 
        else:
             
             st.info("Please wait or select a profile...")
    elif page == "Profiles":
         
         render_profiles_page(profile_names=profile_names)
    else:
        
        pages[page]()

def render_profiles_page(profile_names): 
    
    st.title("👤 Profile Management")
    
    with st.form("new_profile_form", clear_on_submit=True):
        st.subheader("Create a New Profile")
        name = st.text_input("Name*")
        email = st.text_input("Email ID (Important for password recovery)")
        age = st.number_input("Age", min_value=1, max_value=120, step=1)
        contact = st.text_input("Contact Number")
        business_category = st.text_input("Business/Category")
        
        st.markdown("---")
        
        password = st.text_input("Set Password (Optional)", type="password")
        confirm_password = st.text_input("Confirm Password", type="password")
        st.markdown("---")
        
        submitted = st.form_submit_button("Create Profile")
        if submitted:
            if not name:
                st.error("Profile Name is required.")
            elif password != confirm_password:
                 st.error("Passwords do not match.")
            else:
                profile_id = f"P{uuid.uuid4().hex[:4].upper()}"
                new_profile = {
                    "id": profile_id, "name": name, "email": email,
                    "age": age, "contact": contact, "business_category": business_category
                }
                
                if password:
                    new_profile['password'] = password
                
                st.session_state.profiles.append(new_profile)
                
                if profile_id not in st.session_state.journals:
                    st.session_state.journals[profile_id] = pd.DataFrame(columns=["Date", "Account", "Description", "Type", "Debit", "Credit", "Qty", "Transaction ID", "Narration"])
                if profile_id not in st.session_state.custom_accounts:
                    st.session_state.custom_accounts[profile_id] = []
                
                save_data(PROFILES_FILE, st.session_state.profiles)
                save_journals() 
                save_data(CUSTOM_ACCOUNTS_FILE, st.session_state.custom_accounts) 
                st.success(f"Profile for {name} created with ID {profile_id}!")
                st.rerun() 

    # --- ADDED: Edit/Delete Active Profile Section ---
    if st.session_state.logged_in_profile_id:
        st.markdown("---")
        st.subheader("⚙️ Edit / Delete Active Profile")
        
        active_id = st.session_state.logged_in_profile_id
        current_profile = next((p for p in st.session_state.profiles if p['id'] == active_id), None)
        
        if current_profile:
            with st.expander(f"Edit Details for {current_profile['name']}", expanded=False):
                with st.form("edit_profile_form"):
                    st.write("Update Profile Information:")
                    e_name = st.text_input("Name", value=current_profile['name'])
                    e_email = st.text_input("Email ID", value=current_profile.get('email', ''))
                    e_age = st.number_input("Age", value=int(current_profile.get('age', 18)), min_value=1)
                    e_contact = st.text_input("Contact Number", value=current_profile.get('contact', ''))
                    e_cat = st.text_input("Business/Category", value=current_profile.get('business_category', ''))
                    
                    st.markdown("#### Security Check (Required to Save)")
                    old_pass_check = st.text_input("Enter Old Password (Required)", type="password", help="You must enter your current password to save any changes.")
                    
                    st.markdown("#### Change Password (Optional)")
                    st.caption("Leave these blank if you do not want to change your password.")
                    new_pass = st.text_input("New Password", type="password")
                    confirm_new_pass = st.text_input("Confirm New Password", type="password")
                    
                    if st.form_submit_button("Update Profile"):
                        current_stored_pass = current_profile.get('password')
                        
                        # Check Old Password
                        if old_pass_check != current_stored_pass:
                            st.error("Incorrect Old Password. You cannot make changes without verifying your current password.")
                        elif new_pass and new_pass != confirm_new_pass:
                            st.error("New passwords do not match.")
                        else:
                            # Update values
                            current_profile['name'] = e_name
                            current_profile['email'] = e_email
                            current_profile['age'] = e_age
                            current_profile['contact'] = e_contact
                            current_profile['business_category'] = e_cat
                            
                            # Update password only if provided
                            if new_pass:
                                current_profile['password'] = new_pass
                                
                            save_data(PROFILES_FILE, st.session_state.profiles)
                            st.success("Profile updated successfully!")
                            st.rerun()
            
            #st.markdown("####  Danger Zone")
            col_del_1, col_del_2 = st.columns([1, 4])
            with col_del_1:
                if st.button("Delete Profile", type="primary", use_container_width=True):
                     st.session_state.confirm_delete_profile = True
            
            if st.session_state.get('confirm_delete_profile'):
                col_confirm_1, col_confirm_2 = st.columns(2)
                with col_confirm_1:
                    if st.button("Yes, Delete Permanently"):
                        # 1. Remove from profiles list
                        st.session_state.profiles = [p for p in st.session_state.profiles if p['id'] != active_id]
                        
                        # 2. Clean up Journals
                        if active_id in st.session_state.journals:
                            del st.session_state.journals[active_id]
                            
                        # 3. Clean up Custom Accounts
                        if active_id in st.session_state.custom_accounts:
                            del st.session_state.custom_accounts[active_id]
                            
                        # 4. Save Changes
                        save_data(PROFILES_FILE, st.session_state.profiles)
                        save_journals() 
                        save_data(CUSTOM_ACCOUNTS_FILE, st.session_state.custom_accounts)
                        
                        # 5. Reset State
                        st.session_state.logged_in_profile_id = None
                        st.session_state.active_profile_id = None
                        st.session_state.forgot_pass_mode = False
                        
                        st.success("Profile deleted successfully.")
                        st.rerun()
                        
                with col_confirm_2:
                    if st.button("Cancel Delete"):
                        st.session_state.confirm_delete_profile = False
                        st.rerun()

    st.markdown("---")
    st.subheader("Existing Profiles")
    if not st.session_state.profiles:
        st.info("No profiles found. Create one above to get started.")
    else:
        
        display_profiles = [{k: v for k, v in p.items() if k != 'password'} for p in st.session_state.profiles]
        profile_df = pd.DataFrame(display_profiles)
        st.dataframe(profile_df)
    
    st.markdown("---")
    st.subheader("Manage Custom Accounts")
    
    active_profile_id = st.session_state.get('logged_in_profile_id')
    if active_profile_id:
        
        st.write(f"Adding custom accounts for: {profile_names.get(active_profile_id, 'Unknown Profile')}")
        with st.form("new_account_form", clear_on_submit=True):
            st.write("Create a new account for the active profile:")
            new_acc_name = st.text_input("New Account Name")
            new_acc_type = st.selectbox("Account Type", options=list(set(ACCOUNT_TYPES.values())))
            
            # --- MODIFIED: Rule 2: Added conditional inputs for Capital opening balance ---
            opening_balance = 0.0
            funded_from = "None"
            
            if new_acc_type == "Capital":
                st.caption("If you want an opening balance, enter it and select the funding account (Cash or Bank).") # Rule 4
                opening_balance = st.number_input(
                    "Opening Balance (₹)", 
                    min_value=0.0, 
                    value=0.0, 
                    format="%.2f",
                    key="capital_opening_balance_input"
                )
                funded_from = st.selectbox(
                    "Funded From", 
                    options=["Cash", "Bank", "None"], 
                    index=(0 if opening_balance > 0 else 2), # Default to Cash if balance > 0
                    key="capital_funded_from_select"
                )
            # --- END MODIFIED ---
            
            if st.form_submit_button("Add Account"):
                if not new_acc_name:
                    st.error("Account Name is required.")
                    return
                
                # Rule 2: Validation check
                if new_acc_type == "Capital" and opening_balance > 0 and funded_from == "None":
                     st.error("Please choose a funding account (Cash or Bank) or set Opening Balance to 0.") # Rule 2 block
                     return

                # Rule 1 & 6: Initialize list if missing
                if active_profile_id not in st.session_state.custom_accounts:
                    st.session_state.custom_accounts[active_profile_id] = []
                
                # Rule 4: Unify account-name matching (case-insensitive and strip whitespace)
                cleaned_new_name = new_acc_name.strip()
                is_duplicate = any(acc['name'].strip().lower() == cleaned_new_name.lower() for acc in st.session_state.custom_accounts[active_profile_id])

                if is_duplicate:
                     st.error(f"Account '{new_acc_name}' already exists.")
                else:
                    try: # Rule 5: Safety check for save_data
                        # Rule 1: Save the stripped name
                        st.session_state.custom_accounts[active_profile_id].append({"name": cleaned_new_name, "type": new_acc_type})
                        
                        # Rule 2: Persist changes immediately
                        save_data(CUSTOM_ACCOUNTS_FILE, st.session_state.custom_accounts)
                        
                        st.success(f"Account '{new_acc_name}' added.")

                        # --- MODIFIED: Rule 2: Create Opening Balance Journal Entry ---
                        if new_acc_type == "Capital" and opening_balance > 0 and funded_from != "None":
                            # Create journal entry for opening balance
                            tx_id = str(uuid.uuid4())
                            date = datetime.now().date()
                            
                            new_entries = [
                                {
                                    'Date': pd.to_datetime(date), 
                                    'Account': funded_from, 
                                    'Description': 'Opening balance contribution', 
                                    'Type': 'Asset', 
                                    'Debit': opening_balance, 
                                    'Credit': 0, 
                                    'Qty': None, 
                                    'Transaction ID': tx_id, 
                                    'Narration': f"Opening balance for new Capital account",
                                    'tracking_number': None, 
                                    'payment_plan': None, 
                                    'advance_amount': 0.0, 
                                    'party_name': 'Owner', 
                                    'type': 'system_open', 
                                    'customer': None, 
                                    'used_advance': None, 
                                    'advance_reference': None, 
                                    'master_tracking': None, 
                                    'credit_type': False,
                                    'product_received': False, 
                                    'amount_paid': 0.0, 
                                    'balance_remaining': 0.0, 
                                    'invoice_sent': False
                                },
                                {
                                    'Date': pd.to_datetime(date), 
                                    'Account': 'Capital', 
                                    'Description': 'Opening balance contribution', 
                                    'Type': 'Capital', 
                                    'Debit': 0, 
                                    'Credit': opening_balance, 
                                    'Qty': None, 
                                    'Transaction ID': tx_id, 
                                    'Narration': f"Opening balance for new Capital account",
                                    'tracking_number': None, 
                                    'payment_plan': None, 
                                    'advance_amount': 0.0, 
                                    'party_name': 'Owner', 
                                    'type': 'system_open', 
                                    'customer': None, 
                                    'used_advance': None, 
                                    'advance_reference': None, 
                                    'master_tracking': None, 
                                    'credit_type': False,
                                    'product_received': False, 
                                    'amount_paid': 0.0, 
                                    'balance_remaining': 0.0, 
                                    'invoice_sent': False
                                }
                            ]
                            
                            journal_df = st.session_state.journals.get(active_profile_id, pd.DataFrame(columns=["Date", "Account", "Description", "Type", "Debit", "Credit", "Qty", "Transaction ID", "Narration", "tracking_number", "payment_plan", "advance_amount", "party_name", "type", "customer", "used_advance", "advance_reference", "master_tracking", "credit_type", "product_received", "amount_paid", "balance_remaining", "invoice_sent"]))
                            new_df = pd.DataFrame(new_entries)
                            for col in journal_df.columns:
                                if col not in new_df.columns: new_df[col] = None 
                            new_df = new_df[journal_df.columns] 
                            st.session_state.journals[active_profile_id] = pd.concat([journal_df, new_df], ignore_index=True)
                            save_journals()
                            st.success(f"Opening balance of ₹{opening_balance:,.2f} recorded to Capital via {funded_from}.")
                        # --- END MODIFIED ---

                        st.rerun() # Rule 2: Rerun to refresh UI pickers
                    except Exception as e:
                        st.error(f"Failed to save new account or opening balance: {e}")
                        # If saving failed, prevent continuing
                        return

        st.write("Existing Custom Accounts:")
        custom_accounts = st.session_state.custom_accounts.get(active_profile_id, [])
        if custom_accounts:
            
            custom_accounts_df = pd.DataFrame(custom_accounts)
            custom_accounts_df.insert(0, "Sr. No.", range(1, 1 + len(custom_accounts_df)))
            st.dataframe(custom_accounts_df, hide_index=True) 
        else:
            st.info("No custom accounts created for this profile yet.")
    else:
        st.warning("Select and log in to an active profile to manage custom accounts.")

def get_account_balance(df, account_name, profile_id):
    account_df = df[df['Account'] == account_name]
    debits = account_df['Debit'].sum()
    credits = account_df['Credit'].sum()
    acc_type = get_account_type(profile_id, account_name)
    if acc_type in ['Asset', 'Expense']:
        return debits - credits
    elif acc_type in ['Liability', 'Income', 'Capital']:
        return credits - debits
    return 0

def calculate_closing_capital(profile_id, journal_df):
    """
    Calculates the current closing capital based on the business rules.
    1. If account named exactly "Capital" exists, use its balance.
    2. Otherwise, calculate as (Assets - Liabilities) + Net P/L.
    """
    
    # Check for explicit "Capital" account balance
    if "Capital" in journal_df['Account'].unique():
        capital_balance = get_account_balance(journal_df, "Capital", profile_id)
        return capital_balance, "Capital account"

    # Fallback Calculation
    total_income = journal_df[journal_df['Type'] == 'Income']['Credit'].sum()
    total_expense = journal_df[journal_df['Type'] == 'Expense']['Debit'].sum()
    net_profit_loss = total_income - total_expense
    owners_investment = get_account_balance(journal_df, "Owner's Investment", profile_id)
    calculated_capital = owners_investment + net_profit_loss
    
    return calculated_capital, "A-L fallback"


def render_dashboard():
    
    profile_id = st.session_state.logged_in_profile_id 
    journal_df = st.session_state.journals.get(profile_id, pd.DataFrame())
    
    if journal_df.empty:
        st.info("No transactions yet for this profile.")
        return

    # --- Start Dashboard Changes (Goal: 2x2 Monthly Line Charts) ---

    st.subheader("Key Financials") # Keep existing title
    st.caption("Monthly line charts — use the date range selector above (if present) to filter.") # Rule 9

    # --- KPIS (Rule 3) ---
    total_sales = journal_df[journal_df['Account'] == 'Sales']['Credit'].sum()
    total_purchases = journal_df[journal_df['Account'] == 'Purchases']['Debit'].sum()
    total_income = journal_df[journal_df['Type'] == 'Income']['Credit'].sum()
    total_expense = journal_df[journal_df['Type'] == 'Expense']['Debit'].sum()
    net_profit_loss = total_income - total_expense
    
    # Calculate Capital Balance (Rule 5)
    capital_balance = get_account_balance(journal_df, "Capital", profile_id) if "Capital" in journal_df['Account'].unique() else 0.0

    # Prepare Monthly Data (Rule 1)
    df = journal_df.copy()
    df['Date'] = pd.to_datetime(df['Date'])
    df['Month'] = df['Date'].dt.to_period('M')
    
    # Selling (Sales)
    monthly_sales = df[df['Account'] == 'Sales'].groupby('Month')['Credit'].sum().fillna(0)
    
    # Buying (Purchases)
    monthly_purchases = df[df['Account'] == 'Purchases'].groupby('Month')['Debit'].sum().fillna(0)
    
    # Profit (Income - Expense)
    monthly_income_total = df[df['Type'] == 'Income'].groupby('Month')['Credit'].sum()
    monthly_expense_total = df[df['Type'] == 'Expense'].groupby('Month')['Debit'].sum()
    monthly_profit = monthly_income_total.subtract(monthly_expense_total, fill_value=0)
    
    # Capital & Bank Balances (Rule 5, 6)
    bank_accounts = [acc for acc in journal_df['Account'].unique() if acc in ['Bank'] or get_account_type(profile_id, acc) == 'Asset' and 'Bank' in acc]
    capital_account_names = ["Capital"] if "Capital" in journal_df['Account'].unique() else []

    accounts_to_plot = bank_accounts + capital_account_names
    
    # Calculate cumulative balances for selected accounts
    cumulative_data = {}
    for acc in accounts_to_plot:
        acc_df = df[df['Account'] == acc].copy()
        if acc_df.empty: continue
        
        acc_type = get_account_type(profile_id, acc)
        # Debit increases Asset/Expense, Credit decreases. Reverse for Liability/Income/Capital.
        
        # Balance change: Credit - Debit (for Capital/Liability) or Debit - Credit (for Asset)
        if acc_type in ['Liability', 'Income', 'Capital']:
            acc_df['Change'] = acc_df['Credit'] - acc_df['Debit']
        elif acc_type in ['Asset', 'Expense']:
            acc_df['Change'] = acc_df['Debit'] - acc_df['Credit']
        else:
             acc_df['Change'] = 0 # Should not happen for Capital/Bank
             
        acc_df.sort_values(by='Date', inplace=True)
        acc_df['Running Balance'] = acc_df['Change'].cumsum()
        
        # Aggregate to monthly
        monthly_balance = acc_df.set_index('Date').resample('M')['Running Balance'].last().fillna(method='ffill').fillna(0)
        cumulative_data[acc] = monthly_balance
        
    # Combine monthly cumulative data into one DataFrame
    combined_balance_df = pd.DataFrame(cumulative_data)
    
    # Align all monthly data frames for plotting
    # --- FIX START: Convert PeriodIndex to string for set union and sorting (Rule 1) ---
    all_months_str = sorted(list(set(monthly_sales.index.astype(str)) | set(monthly_purchases.index.astype(str)) | set(monthly_profit.index.astype(str)) | set(combined_balance_df.index.astype(str))))
    
    # Now that we have all month strings, reindex the original PeriodIndex series using the string keys,
    # or recreate the DataFrame using string index directly for simplicity.
    
    # Convert monthly series index to string for direct alignment with all_months_str
    monthly_sales.index = monthly_sales.index.astype(str)
    monthly_purchases.index = monthly_purchases.index.astype(str)
    monthly_profit.index = monthly_profit.index.astype(str)
    combined_balance_df.index = combined_balance_df.index.astype(str)
    
    plot_df = pd.DataFrame({
        "Selling": monthly_sales,
        "Buying": monthly_purchases,
        "Profit": monthly_profit,
    }).reindex(all_months_str).fillna(0)
    
    # Add balance data back to plot_df (aligned index)
    for col in combined_balance_df.columns:
        plot_df[col] = combined_balance_df[col]
    # --- FIX END ---
    
    # Convert string index back to desired month format for plotting (Rule 1)
    # The current string index is 'YYYY-MM'. Let's convert it to 'Mon YYYY' format.
    def format_index(index):
        if not index:
            return index
        try:
            return pd.to_datetime(index).strftime('%b %Y')
        except ValueError:
            return index

    plot_df.index = plot_df.index.map(format_index)
    
    # --- UI Layout (2x2) ---
    col_tl, col_tr = st.columns(2)
    col_bl, col_br = st.columns(2)
    
    # 1. Selling (Top-Left)
    with col_tl:
        st.markdown("#### Pending Receivables (Debtors)")
        st.metric("Pending Receivables (Debtors)", f"₹{get_account_balance(journal_df, 'Debtors (Receivables)', profile_id):,.2f}")# Rule 3
        if plot_df['Selling'].sum() > 0:
            st.line_chart(plot_df[['Selling']], use_container_width=True)
        else:
            st.info("No sales data to display.") # Rule 4
            
    # 2. Buying (Top-Right)
    with col_tr:
        st.markdown("#### Total Expenses")
        st.metric("Total Expenses (Period)", f"₹{total_expense:,.2f}") # Rule 3
        if plot_df['Buying'].sum() > 0:
            st.line_chart(plot_df[['Buying']], use_container_width=True)
        else:
            st.info("No purchase data to display.") # Rule 4

    # 3. Gain / Profit (Bottom-Left)
    with col_bl:
        st.markdown("#### Net Gain / Profit")
        st.metric("Net Profit / Loss (Period)", f"₹{net_profit_loss:,.2f}", delta=f"{net_profit_loss:,.2f}") # Rule 3
        if monthly_profit.sum() != 0:
            st.line_chart(plot_df[['Profit']], use_container_width=True)
        else:
            st.info("No income/expense data to calculate profit.") # Rule 4
            
    # 4. Capital & Bank (Bottom-Right)
    with col_br:
        st.markdown("#### Cash in Hand and Cash at Bank")
        
        # Display combined KPI (Rule 3)
        bank_kpis = [f"Bank: ₹{get_account_balance(journal_df, acc, profile_id):,.2f}" for acc in bank_accounts]
        capital_kpi = f"Capital: ₹{capital_balance:,.2f}" if capital_account_names else "Capital: N/A"
        st.metric("Current Balance", capital_kpi, help=" | ".join(bank_kpis)) # Use combined metric
        
        if accounts_to_plot:
            # Select only the relevant balance columns
            balance_cols = [col for col in accounts_to_plot if col in plot_df.columns]
            if balance_cols:
                 st.line_chart(plot_df[balance_cols], use_container_width=True)
            else:
                 st.info("No balance data to display.") # Fallback for no plotted columns
        else:
            st.info("No Capital or Bank accounts found.") # Rule 6

    # --- Remove old single Capital KPI and trend charts (Rule 8) ---
    # The original KPI block at the top has been replaced by the combined KPI below (Rule 3)
    # The original dashboard trend charts (which were commented out below line 536 in previous versions) are now replaced by the 2x2 grid.


# --- End Dashboard Changes ---


def render_add_transaction():
    
    st.title("✍️ Add Entry (Journal/Contra/Other)")
    st.info("For Sales or Purchases, please use the 'Billing' page from the sidebar.")
    
    # --- ADDED: Year-End Closing Section ---
    st.markdown("---")
    st.subheader("Year-End Closing")
    if st.button("Generate Year-End Closing Entry (Net P/L to Capital)", use_container_width=True):
        generate_closing_entry()
    st.markdown("---")
    # --- END ADDED ---
    
    profile_id = st.session_state.logged_in_profile_id 
    if st.session_state.edit_tx_id:
        render_edit_transaction_form()
    else:
        render_new_transaction_form()
    
    render_journal_entries()

# --- NEW FUNCTION: Year-End Closing Entry (Rule 2) ---
def generate_closing_entry():
    profile_id = st.session_state.logged_in_profile_id
    journal_df = st.session_state.journals.get(profile_id, pd.DataFrame())

    if journal_df.empty:
        st.error("Cannot close year: No transactions found.")
        return

    # 1. Calculate Net P/L
    total_income = journal_df[journal_df['Type'] == 'Income']['Credit'].sum()
    total_expense = journal_df[journal_df['Type'] == 'Expense']['Debit'].sum()
    net_profit_loss = total_income - total_expense
    
    current_datetime = datetime.now()
    date = pd.to_datetime(current_datetime.date()) # Use date only for clean tracking
    
    # 2. Check for Negative Capital (Rule 3)
    # The actual calculation helper returns the fallback if 'Capital' is missing, but here we enforce the check.
    closing_capital, source_hint = calculate_closing_capital(profile_id, journal_df)

    # Rule 3: Block if computed closing capital < 0
    if closing_capital < 0:
        st.error(f"Closing Capital cannot be negative. Current computed capital ({source_hint}) is ₹{closing_capital:,.2f}. Please adjust.")
        return
    # --- END MODIFIED ---

    # 3. Determine Entry details
    tx_id = str(uuid.uuid4())
    
    # Rule 2: Generate tracking number CLS/YYYY-MM/0001
    tracking_number = get_next_tracking_number("CLS", current_datetime, profile_id)
    
    common_data = {
        'Date': date, 'Transaction ID': tx_id, 
        'Description': 'Year-End Closing Entry', 'Qty': None, 
        'tracking_number': tracking_number, 'payment_plan': None, 
        'advance_amount': 0.0, 'party_name': 'System', 
        'type': 'system_close', 'customer': None, 'used_advance': None, 
        'advance_reference': None, 'master_tracking': None, 'credit_type': False,
        'product_received': False, 'amount_paid': 0.0, 'balance_remaining': 0.0, 'invoice_sent': False,
        'invoice_type': None, 'invoice_received': False, 'invoice_total': 0.0, 'balance': 0.0 # Rule 6 additions
    }

    new_entries = []
    
    # Rule 2: Destination is the account named exactly "Capital"
    capital_account_name = "Capital"
    
    if net_profit_loss > 0:
        # Profit: P&L Dr, Capital Cr
        narration = f"Being Net Profit of ₹{net_profit_loss:,.2f} transferred to Capital account."
        new_entries.append({'Account': 'Net P&L', 'Type': 'Income', 'Debit': net_profit_loss, 'Credit': 0, 'Narration': narration, **common_data})
        new_entries.append({'Account': capital_account_name, 'Type': 'Capital', 'Debit': 0, 'Credit': net_profit_loss, 'Narration': narration, **common_data})
    else:
        # Loss: Capital Dr, P&L Cr
        net_loss = abs(net_profit_loss)
        narration = f"Being Net Loss of ₹{net_loss:,.2f} transferred from Capital account."
        new_entries.append({'Account': capital_account_name, 'Type': 'Capital', 'Debit': net_loss, 'Credit': 0, 'Narration': narration, **common_data})
        new_entries.append({'Account': 'Net P&L', 'Type': 'Expense', 'Debit': 0, 'Credit': net_loss, 'Narration': narration, **common_data})

    # 4. Record and Save
    new_df = pd.DataFrame(new_entries)
    
    # --- Mandatory list of all columns for robust DataFrame merging ---
    ALL_COLUMNS = st.session_state.journals.get(profile_id).columns.tolist()
    
    for col in ALL_COLUMNS:
        if col not in new_df.columns: new_df[col] = None 
    new_df = new_df[ALL_COLUMNS] 
    
    st.session_state.journals[profile_id] = pd.concat([journal_df, new_df], ignore_index=True)
    update_tracking_sequence_from_string(tracking_number)
    save_journals()
    
    st.session_state.transaction_message = f"Year-end closing entry recorded successfully with Net P/L: ₹{net_profit_loss:,.2f}. Tracking No: {tracking_number}"
    st.rerun()

# --- NEW HELPER FUNCTION: Create Capital Account quickly (Rules 1-4) ---
def handle_capital_account_creation(profile_id, capital_name, opening_balance, funded_from):
    
    # Rule 4: Validation & safety (Check for duplicates)
    custom_accounts = st.session_state.custom_accounts.get(profile_id, [])
    cleaned_name = capital_name.strip()
    # Check against custom accounts and built-in ACCOUNT_TYPES keys
    is_duplicate = any(acc['name'].strip().lower() == cleaned_name.lower() for acc in custom_accounts) or \
                   cleaned_name.lower() in [key.lower() for key in ACCOUNT_TYPES.keys()]

    if is_duplicate:
         st.session_state.transaction_message = f"Error: Account '{capital_name}' already exists."
         return

    # Rule 2: Behavior on save (Validation for funded balance)
    if opening_balance > 0 and funded_from == "None":
        st.session_state.transaction_message = "Error: Please choose a funding account (Cash or Bank) or set Opening Balance to 0."
        return

    # 1. Create the account (Rule 2/4)
    if profile_id not in st.session_state.custom_accounts:
        st.session_state.custom_accounts[profile_id] = []
    
    st.session_state.custom_accounts[profile_id].append({"name": cleaned_new_name, "type": "Capital"})
    save_data(CUSTOM_ACCOUNTS_FILE, st.session_state.custom_accounts)
    
    # 2. Journaling (Rule 2)
    if opening_balance > 0 and funded_from != "None":
        # Create journal rows (Dr Funded From, Cr Capital)
        tx_id = str(uuid.uuid4())
        date = datetime.now().date()
        
        # Determine the type of the funded account
        # Funded From will always be 'Cash' or 'Bank' and is an Asset.
        funded_type = "Asset" 

        narration = "Opening balance for new Capital account"
        
        common_data = {
            'Date': pd.to_datetime(date), 
            'Transaction ID': tx_id, 
            'Narration': narration,
            'Description': 'Opening balance contribution', 
            'Qty': None, 
            'tracking_number': None, # Rule 2 metadata
            'payment_plan': None, 
            'advance_amount': 0.0, 
            'party_name': 'Owner', 
            'type': 'system_open', 
            'customer': None, 
            'used_advance': None, 
            'advance_reference': None, 
            'master_tracking': None, 
            'credit_type': False,
            'product_received': False, 
            'amount_paid': 0.0, 
            'balance_remaining': 0.0, 
            'invoice_sent': False,
            'invoice_type': None, 
            'invoice_received': False, 
            'invoice_total': 0.0, 
            'balance': 0.0 # Rule 6 additions
        }
        
        new_entries = [
            # Dr [Funded From Account] = Opening Balance
            {'Account': funded_from, 'Type': funded_type, 'Debit': opening_balance, 'Credit': 0, **common_data},
            # Cr [Capital Account Name] = Opening Balance
            {'Account': cleaned_new_name, 'Type': 'Capital', 'Debit': 0, 'Credit': opening_balance, **common_data}
        ]
        
        journal_df = st.session_state.journals.get(profile_id, pd.DataFrame(columns=["Date", "Account", "Description", "Type", "Debit", "Credit", "Qty", "Transaction ID", "Narration", "tracking_number", "payment_plan", "advance_amount", "party_name", "type", "customer", "used_advance", "advance_reference", "master_tracking", "credit_type", "product_received", "amount_paid", "balance_remaining", "invoice_sent"]))
        new_df = pd.DataFrame(new_entries)
        
        # Ensure all columns exist for concatenation (backward compatibility Rule 5)
        ALL_COLUMNS = st.session_state.journals.get(profile_id).columns.tolist()
        for col in ALL_COLUMNS:
            if col not in new_df.columns: new_df[col] = None 
        new_df = new_df[ALL_COLUMNS]
        
        st.session_state.journals[profile_id] = pd.concat([journal_df, new_df], ignore_index=True)
        save_journals() # Persist the journal rows (Rule 2)
        
        st.session_state.transaction_message = f"Capital account '{cleaned_new_name}' created and opening balance of ₹{opening_balance:,.2f} recorded via {funded_from}."
    else:
        st.session_state.transaction_message = f"Capital account '{cleaned_new_name}' created."
    
    # Rule 3: Immediate visibility
    st.rerun()

# --- End NEW HELPER FUNCTION ---


# --- Helper function for Capital Protection ---
def calculate_current_capital(profile_id):
    # This helper is used for checking if a non-closing transaction (like Owner's Draw) 
    # would make the capital negative. We must use the *same* logic as Rule 2.
    journal_df = st.session_state.journals.get(profile_id, pd.DataFrame())
    if journal_df.empty:
        return 0.0
        
    # Rule 2 implementation for capital check
    calculated_capital, _ = calculate_closing_capital(profile_id, journal_df)
    return calculated_capital


# --- NEW HELPER: Get Advance Balance ---
def get_customer_advance_balance(profile_id, customer_name):
    df = st.session_state.journals.get(profile_id, pd.DataFrame())
    if df.empty or 'type' not in df.columns: return 0.0
    
    adv_txs = df[
        (df['type'] == 'advance') & 
        (df['customer'].str.lower() == customer_name.lower()) &
        (pd.notna(df['advance_amount']))
    ]
    total_received = adv_txs['advance_amount'].sum()

    used_txs = df[
        (df['customer'].str.lower() == customer_name.lower()) & 
        (pd.notna(df['used_advance']))
    ]
    total_used = used_txs['used_advance'].sum()
        
    return total_received - total_used

# --- NEW HELPER FUNCTIONS FOR TRACKING ---
def load_tracking_sequences():
    return load_data(TRACKING_SEQ_FILE) or {}

def save_tracking_sequences(data):
    save_data(TRACKING_SEQ_FILE, data)

def get_next_tracking_number(series, date_obj, profile_id):
    """
    Generates next tracking number for a series (INV/PUR/CLS).
    Uses external sequence file for persistence.
    Format: SERIES/YYYY-MM/000001
    """
    seq_data = load_tracking_sequences()
    ym = date_obj.strftime('%Y-%m')
    key = f"{series}-{ym}"
    
    current_seq = seq_data.get(key, 0)
    next_seq = current_seq + 1
    
    # Check journal for collisions (safety)
    journal_df = st.session_state.journals.get(profile_id, pd.DataFrame())
    formatted_num = f"{series}/{ym}/{next_seq:06d}"
    
    if not journal_df.empty and 'tracking_number' in journal_df.columns:
        existing = journal_df['tracking_number'].dropna().astype(str).values
        while formatted_num in existing:
            next_seq += 1
            formatted_num = f"{series}/{ym}/{next_seq:06d}"
            
    return formatted_num

def update_tracking_sequence_from_string(tracking_number):
    """
    Parses a tracking number string and updates the sequence file if valid format.
    """
    if not tracking_number: return
    
    match = re.match(r'^([A-Z]+)/(\d{4}-\d{2})/(\d+)$', tracking_number.split(' - ')[0]) # Ignore appended text
    if match:
        series, ym, num_str = match.groups()
        num = int(num_str)
        key = f"{series}-{ym}"
        
        seq_data = load_tracking_sequences()
        current_max = seq_data.get(key, 0)
        
        if num > current_max:
            seq_data[key] = num
            save_tracking_sequences(seq_data)

def render_new_transaction_form():
    
    profile_id = st.session_state.logged_in_profile_id 
    
    # --- NEW FEATURE: Quick Capital Account Creation (Rule 1) ---
    st.markdown("---")
    st.subheader("Quick Setup: Create Capital Account")
    
    # Rule 1: Add checkbox/button
    create_capital = st.checkbox("Create Capital Account", key="create_capital_check_main")
    
    if create_capital:
        # Use a form to isolate the submission, but keep clear_on_submit=False so values don't disappear on error
        with st.form("create_capital_account_form", clear_on_submit=False): 
            # Rule 1: Show inputs
            capital_name = st.text_input("Capital Account Name", value="Capital", key="cap_acc_name_input_main")
            # Rule 1: Number input
            opening_balance = st.number_input("Opening Balance (₹)", min_value=0.0, value=0.0, format="%.2f", key="cap_open_bal_input_main")
            # Rule 1: Selectbox with options (default "Cash" if balance > 0, else "None" is a better default)
            funded_from = st.selectbox("Funded From", options=["Cash", "Bank", "None"], index=(0 if opening_balance > 0 else 2), key="cap_funded_from_select_main")
            
            submitted = st.form_submit_button("Create Account & Record Opening Balance", type="primary")

            if submitted:
                # Rule 2, 3, 4: Call helper to handle validation, creation, and journaling
                handle_capital_account_creation(profile_id, capital_name, opening_balance, funded_from)
    
    st.markdown("---")
    # --- END NEW FEATURE ---
    
    # Rule 3: Get the latest custom accounts 
    custom_accounts = st.session_state.custom_accounts.get(profile_id, [])
    
    CREATE_NEW_ACCOUNT_OPTION = "--- Create a New Account ---"

    col1, col2 = st.columns(2)
    with col1:
        transaction_type = st.radio("Type:", ("Receipt/Income", "Payment/Expenses"), horizontal=True)
    with col2:
        date = st.date_input("Date", datetime.now())

    if transaction_type == "Receipt/Income": # Was "I Received Money" in options
        
        default_accounts = [acc for acc, type in ACCOUNT_TYPES.items() if type in ['Income', 'Liability', 'Capital'] and acc != 'Sales']
        custom_options = [acc['name'] for acc in custom_accounts if acc['type'] in ['Income', 'Liability', 'Capital']]
        account_options = default_accounts + custom_options + [CREATE_NEW_ACCOUNT_OPTION]
        account = st.selectbox("Source of money? (e.g., Rent Received, Loan)", account_options)
    else:
        
        default_accounts = [acc for acc, type in ACCOUNT_TYPES.items() if type in ['Expense', 'Asset'] and acc not in ['Cash', 'Bank', 'Input SGST', 'Input CGST', 'Purchases']]
        custom_options = [acc['name'] for acc in custom_accounts if acc['type'] in ['Expense', 'Asset']]
        account_options = default_accounts + custom_options + [CREATE_NEW_ACCOUNT_OPTION]
        account = st.selectbox("Spent on? (e.g., Rent Paid, Salaries)", account_options)
    
    new_acc_name = ""
    new_acc_type = ""
    if account == CREATE_NEW_ACCOUNT_OPTION:
        st.info("Define your new account below. It will be saved for future use.")
        new_acc_name = st.text_input("New Account Name")
        if transaction_type == "Receipt/Income":
            allowed_types = ["Income", "Liability", "Capital"]
        else: 
            allowed_types = ["Expense", "Asset"]
        new_acc_type = st.selectbox("New Account Type", options=allowed_types)

    # --- MODIFIED: Updated Payment Modes ---
    payment_modes_list = [
        "Cash",
        "Bank Transfer / NEFT / RTGS",
        "UPI (Google Pay / PhonePe / PayTM)",
        "Cheque Received",
        "Card Swipe (POS)",
        "Online Payment Gateway (Razorpay, PayU, etc.)",
        "IMPS",
        "Demand Draft (DD)",
        "Wallet Payment (PayTM Wallet, Amazon Pay Wallet)",
        "Contra Transfer From Other Bank",
        # Custom Capital Payment Mode
        "Capital", # New payment mode for Capital withdrawal/contribution
        # Credit/Advance modes (These skip Capital check)
        "On Credit (Payable)", "On Credit (Receivable)", "Vendor Credit", "Customer Credit", 
        "Credit Note Adjustment", 
        "Customer Advance Received", "Advance Money Received" 
    ]
    
    payment_mode = st.selectbox("Payment Mode", payment_modes_list)
    
    # --- ADDED: Tracking Number UI for Purchases (Rule 1) ---
    tracking_number = None
    # NEW TRACKING METADATA INITIALIZATION
    product_received = False
    amount_paid_display = 0.0 # Will be calculated on save
    balance_remaining_display = 0.0 # Will be calculated on save
    invoice_sent = False # Default key value (will be overwritten if tracking used)
    
    # Rule 7: Tracking helper text
    tracking_helper_text = "Invoice Received = pay later. Record payments later to reduce balance."
    
    use_pur_tracking = False
    emi_plan = None # Initialize EMI plan
    
    if transaction_type == "Payment/Expenses":
        st.markdown("---")
        # Rule 1: Change description
        use_pur_tracking = st.checkbox("Use Tracking Number (Purchase Invoice Received)", key="track_pur_check") # UX: added helper text
        if use_pur_tracking:
            col_t1, col_t2 = st.columns([3, 1])
            if col_t2.button("Auto-generate", key="track_pur_btn"):
                st.session_state.pur_tracking_val = get_next_tracking_number("PUR", date, profile_id)
            
            tracking_number = col_t1.text_input("Tracking Number", value=st.session_state.pur_tracking_val, key="track_pur_input")
            
            # --- NEW UI FIELDS (Rule 1) ---
            st.subheader("Invoice/Tracking Status")
            
            # Read-only displays (Rule 1) - REMOVED KEY ARGUMENTS
            st.metric("Amount Paid (₹)", f"₹{amount_paid_display:,.2f}", delta="0.00", delta_color="off") 
            st.metric("Balance Remaining (₹)", f"₹{balance_remaining_display:,.2f}")
            
            col_trk1, col_trk2 = st.columns(2)
            # Checkbox 1 (Rule 1)
            product_received = col_trk1.checkbox("Product received", value=False, key="product_received_check_pur")
            # Checkbox 2 (Rule 1)
            invoice_sent = col_trk2.checkbox("Invoice sent", value=False, key="invoice_sent_check_pur") 
            
            st.caption(tracking_helper_text) # Rule 7
            st.markdown("---")
            
            # --- Rule 1: EMI Section ---
            with st.expander("EMI / Installment Plan (optional)", expanded=False):
                use_emi = st.checkbox("Use EMI / Installments", key="use_emi_pur")
                if use_emi:
                    st.info("The EMI schedule will be based on the final calculated invoice total.")
                    
                    # Estimate total amount based on inputs entered so far
                    temp_base = st.session_state.get('base_amount_input', 0.0) # Assume this input exists below
                    temp_total = temp_base * (1 + st.session_state.get('gst_rate_input', 0.0) / 100)
                    st.write(f"Total Invoice Amount (Estimated): **₹{temp_total:,.2f}**")
                    
                    col_emi_1, col_emi_2 = st.columns(2)
                    installments = col_emi_1.number_input("Number of Installments (N)", min_value=1, value=3, step=1, key="num_install_pur")
                    frequency = col_emi_2.selectbox("Installment Frequency", ["Monthly", "Weekly"], key="freq_pur")
                    
                    first_date = st.date_input("First Installment Date", datetime.now().date(), key="first_date_pur")
                    
                    # Optional Installment Amount Override
                    install_amount_override = st.number_input("Installment Amount (Optional Override)", min_value=0.0, format="%.2f", key="amt_override_pur")
                    
                    if st.button("Calculate EMI Schedule", key="calc_emi_pur"):
                         # Store parameters temporarily
                         st.session_state.emi_params_pur = {
                             'installments': installments, 'frequency': frequency, 'first_date': first_date.strftime('%Y-%m-%d'),
                             'amount_override': install_amount_override
                         }
                    
                    if st.session_state.get('emi_params_pur'):
                         st.info("EMI schedule ready to be created upon transaction record.")
                         # Simulate calculation for UX display
                         
            
            # --- End EMI Section ---
    # --- END ADDED ---

    # --- ADDED: Advance Amount UI ---
    advance_val = 0.0
    advance_customer = ""
    
    if payment_mode == "Advance Money Received":
        st.info("Recording Advance Received from Customer.")
        advance_customer = st.text_input("Customer Name", key="adv_cust_name")
        advance_val = st.number_input("Advance Amount", min_value=0.01, format="%.2f", key="adv_amt_input")
    # --- END ADDED ---
    
    # --- Helper Text for Credit ---
    CREDIT_MODES = ["On Credit (Payable)", "On Credit (Receivable)", "Vendor Credit", "Customer Credit", "Credit Note Adjustment", "Customer Advance Received", "Advance Money Received", "Contra Transfer From Other Bank", "Capital"]
    is_credit_mode = payment_mode in CREDIT_MODES
    if is_credit_mode:
        if payment_mode == "Capital":
            st.caption("Capital/Owner's Equity: This transaction is treated as a direct withdrawal from/contribution to the business by the owner.")
        else:
            st.caption("Credit/Internal Transfer: Capital check is skipped as no actual cash leaves the business.")
        
    narration = st.text_input("Narration (Particulars)", placeholder="e.g., Being rent paid for office")

    entry_method = st.radio("How to enter amount:", ("By Total Amount", "By Item Details"), horizontal=True)
    
    if entry_method == "By Item Details":
        st.write("---")
        c_name, c_color = st.columns(2)
        item_name = c_name.text_input("Item Name")
        item_color = c_color.text_input("Color (Optional)")
        c_qty, c_rate = st.columns(2)
        qty_input = c_qty.number_input("Quantity", min_value=1, step=1)
        rate_input = c_rate.number_input("Rate / Item (₹)", min_value=0.01, format="%.2f")
        st.write("---")
    else:
        # If Advance Mode, force base amount input to match or just use normal input
        if payment_mode == "Advance Money Received":
             base_amount_input = advance_val
        else:
             base_amount_input = st.number_input("Amount (₹) (before tax)", min_value=0.01, format="%.2f", key="base_amount_input")

    add_discount = st.checkbox("Add Discount?")
    discount_value = 0.0
    discount_type = "Fixed (₹)"
    if add_discount:
        col_disc_1, col_disc_2 = st.columns(2)
        discount_type = col_disc_1.radio("Discount Type", ["Fixed (₹)", "Percentage (%)"])
        discount_value = col_disc_2.number_input("Discount Value", min_value=0.0, format="%.2f")

    add_gst = st.checkbox("Add GST?")
    gst_rate_input = 0.0
    if add_gst:
        gst_rate_input = st.number_input("GST Rate (%)", min_value=0.0, format="%.2f", key="gst_rate_input")

    if st.button("Record Transaction", use_container_width=True):
        final_account_name = account
        if account == CREATE_NEW_ACCOUNT_OPTION:
            if not new_acc_name:
                st.error("Please provide a name for the new account.")
                return
            
            # Rule 1 & 6: Initialize list if missing
            if profile_id not in st.session_state.custom_accounts:
                st.session_state.custom_accounts[profile_id] = []
                
            # Rule 4: Unify account-name matching (case-insensitive and strip whitespace)
            cleaned_new_name = new_acc_name.strip()
            is_duplicate = any(acc['name'].strip().lower() == cleaned_new_name.lower() for acc in st.session_state.custom_accounts[profile_id])

            if is_duplicate:
                st.error(f"Account '{new_acc_name}' already exists for this profile.")
                return

            try: # Rule 5: Safety check for save_data
                # Rule 1: Save the stripped name
                st.session_state.custom_accounts[profile_id].append({"name": cleaned_new_name, "type": new_acc_type})
                
                # Rule 2: Persist changes immediately
                save_data(CUSTOM_ACCOUNTS_FILE, st.session_state.custom_accounts)
                
                final_account_name = cleaned_new_name
                st.success(f"New account '{new_acc_name}' created and selected! Refreshing options...")
                
                # Rule 2 & 3: Rerunning forces the picker to reload with the new account
                st.rerun() 
            except Exception as e:
                st.error(f"Failed to save new account: {e}")
                return # Block transaction recording if account saving failed.


        qty, description = (qty_input, f"{item_name} ({item_color})" if item_color else item_name) if entry_method == "By Item Details" else (1, None)
        base_amount = (qty_input * rate_input) if entry_method == "By Item Details" else base_amount_input
        
        if payment_mode == "Advance Money Received":
             base_amount = advance_val
             if not advance_customer:
                 st.error("Customer Name is required for Advance Receipt.")
                 return
        
        discount_amount = 0.0
        if add_discount:
            if discount_type == "Percentage (%)":
                discount_amount = base_amount * (discount_value / 100)
            else: 
                discount_amount = discount_value

        taxable_amount = base_amount - discount_amount
        # --- FIX: Initialize sgst_rate and cgst_rate ---
        sgst_rate = 0.0
        cgst_rate = 0.0
        if add_gst:
             sgst_rate = (gst_rate_input / 2)
             cgst_rate = (gst_rate_input / 2)
        # --- END FIX ---
        
        # Calculate full cash/bank amount outflow/inflow
        sgst_amount = taxable_amount * (sgst_rate / 100)
        cgst_amount = taxable_amount * (cgst_rate / 100)
        total_cash_impact = taxable_amount + sgst_amount + cgst_amount
        
        # --- ADDED: Uniqueness Check for Tracking ---
        if tracking_number:
            journal_df = st.session_state.journals.get(profile_id, pd.DataFrame())
            if not journal_df.empty and 'tracking_number' in journal_df.columns:
                if tracking_number in journal_df['tracking_number'].dropna().astype(str).values:
                    st.error(f"Tracking number already used. Please change or auto-generate.")
                    return
        # --- END CHECK ---

        # --- MODIFIED: Capital Protection Check (Rule 1, 2, 5) ---
        # Capital check runs ONLY for Payments AND when not a credit/contra mode
        
        if transaction_type == "Payment/Expenses" and payment_mode != "Capital":
            # This block handles EXPENSE payments (which reduce P/L and thus capital)
            current_capital = calculate_current_capital(profile_id)
            
            selected_type = get_account_type(profile_id, final_account_name)
            if selected_type == "Unknown" and new_acc_type: selected_type = new_acc_type
            
            capital_impact = base_amount
            
            if selected_type == "Asset":
                # Asset acquisition: Asset DR, Cash CR. No net impact on Capital (P/L is unaffected).
                capital_impact = 0
            
            if (current_capital - capital_impact) < 0:
                if selected_type == "Expense" or final_account_name == "Owner's Investment" or selected_type == "Capital":
                    # Rule 3: Blocking logic for normal non-closing transactions that would make capital negative
                    st.error("This expense or withdrawal would cause Capital to become negative. Transaction blocked. (Closing Capital Check)")
                    return
        
        # --- Cash Balance Check (Rule 5) ---
        # Only run if paying by actual cash/bank (not credit or Capital withdrawal)
        CREDIT_MODES_FOR_CASH_CHECK = ["On Credit (Payable)", "On Credit (Receivable)", "Vendor Credit", "Customer Credit", "Credit Note Adjustment", "Customer Advance Received", "Advance Money Received", "Contra Transfer From Other Bank", "Capital"]
        is_cash_bank_payment = (transaction_type == "Payment/Expenses" and 
                                payment_mode not in CREDIT_MODES_FOR_CASH_CHECK)
        
        if payment_mode == "Cash" and is_cash_bank_payment:
             journal_df = st.session_state.journals.get(profile_id, pd.DataFrame())
             curr_cash = get_account_balance(journal_df, "Cash", profile_id)
             if (curr_cash - total_cash_impact) < 0: # Check against full amount including tax/discount
                  st.error(f"Insufficient Cash Balance (₹{curr_cash:,.2f}). Transaction stopped.")
                  return
        
        # --- Capital Withdrawal Check (if payment is funded by Capital) (Rule 5) ---
        if payment_mode == "Capital" and transaction_type == "Payment/Expenses":
            current_capital = calculate_current_capital(profile_id)
            if (current_capital - total_cash_impact) < 0:
                # Rule 3: Blocking logic for Capital payment mode withdrawal
                st.error(f"Capital withdrawal of ₹{total_cash_impact:,.2f} would cause Capital to be negative. Transaction blocked. (Closing Capital Check)")
                return

        # --- END Capital Protection ---
        
        # --- Party Name Logic ---
        party_name = None
        if transaction_type == "Receipt/Income": # Was "I Received Money"
            party_name = final_account_name # The payer default
        elif transaction_type == "Payment/Expenses" and payment_mode == "Vendor Credit":
             party_name = final_account_name # The payee
        
        # If Advance Received, overwrite party name with customer input
        if payment_mode == "Advance Money Received":
            party_name = advance_customer

        # Adv metadata
        adv_meta = advance_val if payment_mode == "Advance Money Received" else 0.0

        # --- NEW TRACKING METADATA & EMI LOGIC (Rule 1, 2) ---
        # Initialize default metadata for all entries
        invoice_type_meta = None
        invoice_received_meta = False
        invoice_total_meta = 0.0
        initial_paid = 0.0
        balance_init = 0.0
        
        is_credit_purchase_or_tracked = (transaction_type == "Payment/Expenses" and (use_pur_tracking or payment_mode == "On Credit (Payable)"))
        
        if is_credit_purchase_or_tracked:
            invoice_type_meta = "purchase" # Rule 1
            invoice_received_meta = True # Rule 1
            invoice_total_meta = total_cash_impact # Total invoice value (including tax)
            
            # --- Rule 1: Check and create EMI schedule if selected ---
            if use_pur_tracking and st.session_state.get('use_emi_pur'):
                 emi_params = st.session_state.get('emi_params_pur')
                 if emi_params:
                      # Generate schedule (Rule 2)
                      emi_plan = generate_emi_schedule(
                          total_cash_impact, 
                          emi_params['installments'], 
                          emi_params['frequency'], 
                          datetime.strptime(emi_params['first_date'], '%Y-%m-%d').date(),
                          emi_params['amount_override']
                      )
                      if 'error' in emi_plan:
                          st.error(f"EMI Setup Error: {emi_plan['error']}")
                          return
                      st.session_state.emi_params_pur = None # Clear params after successful use
                      
                      # Since EMI is used, payment mode must be non-cash initially
                      initial_paid = 0.0
                      balance_init = total_cash_impact
            # --- End EMI schedule check ---

            # If paid by cash/bank (not credit), then it's fully paid initially
            elif not is_credit_mode: 
                initial_paid = total_cash_impact
                balance_init = 0.0
            else: 
                # If on credit, initial_paid is 0.0 and balance is full amount
                initial_paid = 0.0
                balance_init = total_cash_impact
            
            # Rule 1: Purchase manual tracking: append " - Invoice Received"
            if tracking_number and " - Invoice Received" not in tracking_number and not tracking_number.startswith("PUR/"):
                tracking_number += " - Invoice Received"
                
        # Non-purchase tracked expenses still use the generic tracking fields:
        if use_pur_tracking and not is_credit_purchase_or_tracked:
             # This is a tracked expense that is paid now, not an invoice received to pay later
             initial_paid = total_cash_impact
             balance_init = 0.0
             invoice_total_meta = total_cash_impact
             # Clear any pending EMI config for non-tracked entries
             emi_plan = None


        tracking_metadata = {
            "product_received": product_received if use_pur_tracking else False,
            "invoice_sent": invoice_sent if use_pur_tracking else False,
            "amount_paid": initial_paid,
            "balance_remaining": balance_init,
            "invoice_type": invoice_type_meta,
            "invoice_received": invoice_received_meta,
            "invoice_total": invoice_total_meta,
            "balance": balance_init, # Rule 6 alias
            "payment_plan": json.dumps(emi_plan) if emi_plan else None # Rule 2: Save EMI plan
        }
        # --- END NEW TRACKING METADATA LOGIC ---
        
        # Must pass payment_plan as a raw value (not unpacked from **tracking_metadata) if it's explicitly generated
        add_transaction(profile_id, date, final_account_name, base_amount, qty, sgst_rate, cgst_rate, description, narration, payment_mode, discount_amount, party_name=party_name, advance_amount=adv_meta, customer_name_adv=advance_customer, tracking_number=tracking_number, **tracking_metadata) # Added tracking_metadata
        st.session_state.transaction_message = "Transaction recorded successfully!"
        
        # Reset temp tracking
        st.session_state.pur_tracking_val = ""
        st.rerun()

# --- ADDED FUNCTION ---
def render_last_invoice_summary():
    """
    Displays a summary of the last created invoice, resembling the user's image.
    This summary is cleared after being displayed once.
    """
    summary = st.session_state.get('last_invoice_summary')
    
    if summary:
        st.markdown("---")
        st.subheader("Last Invoice Summary")
        
        with st.container(border=True):
            # --- Part 1: Main Table (like image) ---
            # --- MODIFIED TO SHOW ALL ITEMS ---
            items = summary.get("items", [])
            if not items:
                st.warning("No items found in last invoice summary.")
                st.session_state.last_invoice_summary = None # Clear bad data
                return

            line_item_data = []
            for i, item in enumerate(items, 1):
                line_item_data.append({
                    "Sl. No.": i,
                    "Description of Goods": item.get("Description", "N/A"),
                    "Quantity": f'{item.get("Quantity", 0)} No',
                    "Rate": f'{item.get("Rate", 0.0):,.2f}',
                    "Amount": f'{item.get("Amount", 0.0):,.2f}'
                })
            
            line_item_df = pd.DataFrame(line_item_data)
            # --- END MODIFICATION ---

            st.dataframe(line_item_df, hide_index=True, use_container_width=True,
                         column_order=["Sl. No.", "Description of Goods", "Quantity", "Rate", "Amount"])
            
            # --- Part 2: Tax additions (like image) ---
            # Use columns for a clean, right-aligned summary
            st.markdown("---")
            col1, col2 = st.columns([2, 1]) # Give more space to labels
            with col1:
                if summary.get('discount_amount', 0.0) > 0:
                    st.markdown("<p style='text-align: right; margin-bottom: 0;'>Discount</p>", unsafe_allow_html=True)
                st.markdown("<p style='text-align: right; margin-bottom: 0;'>CGST</p>", unsafe_allow_html=True)
                st.markdown("<p style='text-align: right; margin-bottom: 0;'>SGST</p>", unsafe_allow_html=True)
                st.markdown("<h4 style='text-align: right; margin-top: 5px;'>Total</h4>", unsafe_allow_html=True)
            with col2:
                if summary.get('discount_amount', 0.0) > 0:
                    st.markdown(f"<p style='text-align: right; margin-bottom: 0;'>({summary.get('discount_amount', 0.0):,.2f})</p>", unsafe_allow_html=True)
                st.markdown(f"<p style='text-align: right; margin-bottom: 0;'>{summary.get('cgst_amount', 0.0):,.2f}</p>", unsafe_allow_html=True)
                st.markdown(f"<p style='text-align: right; margin-bottom: 0;'>{summary.get('sgst_amount', 0.0):,.2f}</p>", unsafe_allow_html=True)
                st.markdown(f"<h4 style='text-align: right; margin-top: 5px;'>₹ {summary.get('total_amount', 0.0):,.2f}</h4>", unsafe_allow_html=True)
            
            # --- Part 3: Tax Summary Table (like image) ---
            st.markdown("---")
            st.markdown("Tax Summary Breakdown")
            tax_summary_data = {
                "Taxable Value": [f"{summary.get('taxable_amount', 0.0):,.2f}"],
                "Central Tax Rate": [f"{summary.get('cgst_rate_percent', 0.0):.2f}%"],
                "Central Tax Amount": [f"{summary.get('cgst_amount', 0.0):,.2f}"],
                "State Tax Rate": [f"{summary.get('sgst_rate_percent', 0.0):.2f}%"],
                "State Tax Amount": [f"{summary.get('sgst_amount', 0.0):,.2f}"],
                "Total Tax Amount": [f"{summary.get('total_tax', 0.0):,.2f}"],
            }
            # Create DataFrame and set an index name
            tax_summary_df = pd.DataFrame(tax_summary_data, index=["Total"])
            tax_summary_df.index.name = "Summary" 
            st.dataframe(tax_summary_df, use_container_width=True)
        
        # Clear the summary so it only shows once, just like the download button
        st.session_state.last_invoice_summary = None
# --- END ADDED FUNCTION ---

# --- New Billing Pages ---
def render_sales_invoice_page(profile_names):
    render_sales_invoice_form(profile_names=profile_names)

    # --- ADDED LINE ---
    render_last_invoice_summary() 

    st.markdown("---")
    # --- MODIFIED: Replaced render_journal_entries with past bills report ---
    st.subheader("Past Bills")
    profile_id = st.session_state.logged_in_profile_id
    journal_df = st.session_state.journals.get(profile_id, pd.DataFrame())
    
    # Check if journal is empty or if there are no income-type entries
    income_accounts = [acc for acc, typ in ACCOUNT_TYPES.items() if typ == 'Income']
    custom_income = [acc['name'] for acc in st.session_state.custom_accounts.get(profile_id, []) if acc['type'] == 'Income']
    all_income_accounts = income_accounts + custom_income
    
    if journal_df.empty or journal_df[journal_df['Account'].isin(all_income_accounts)].empty:
        st.info("No past bills found for this profile.")
    else:
        # Call the new function, but without the download button
        render_past_bills_report(profile_id, journal_df, show_download_button=False) 
    # --- END MODIFICATION ---

# --- NEW FUNCTION: Auto-Generate Tracking Number ---
# Moved above to be globally accessible, renamed to avoid conflict if any
# (Already defined above, deleting duplicate definition here if any)

def render_sales_invoice_form(profile_names):
    
    # --- MODIFIED BLOCK ---
    col1, col2 = st.columns([2, 1]) # Give title more space

    with col1:
        st.title("🧾 Create Invoice / Bill")

    with col2:
        # Show download button at the top if a file is ready
        if st.session_state.get('last_invoice_text'):
            st.write(" ") # Add a little space to align vertically
            st.download_button(
                label="⬇️ Download Last Invoice (TXT)", # Added icon
                data=st.session_state.last_invoice_text,
                file_name=st.session_state.last_invoice_filename,
                mime='text/plain',
                key='download_last_invoice',
                use_container_width=True # Make button fill column
            )
            # Clear it after rendering
            st.session_state.last_invoice_text = None
            st.session_state.last_invoice_filename = None
    # --- END OF MODIFIED BLOCK ---

    profile_id = st.session_state.logged_in_profile_id
    custom_accounts = st.session_state.custom_accounts.get(profile_id, [])
    
    CREATE_NEW_ACCOUNT_OPTION = "--- Create a New Account ---"
 
    transaction_type = "I Received Money" 
        
    # Seller/Buyer Info
    seller_name = profile_names.get(profile_id, "Your Company")
    col1, col2 = st.columns(2)
    with col1:
        st.text_input("Seller Name", value=seller_name, disabled=True)
    with col2:
        buyer_name = st.text_input("Buyer Name (Customer)*")
        
    # --- ADDED: Advance Adjustment UI ---
    advance_adj_amount = 0.0
    use_adv = False
    
    if buyer_name:
        avail_adv = get_customer_advance_balance(profile_id, buyer_name)
        if avail_adv > 0:
            st.success(f"Available Advance: ₹{avail_adv:,.2f}")
            use_adv = st.checkbox("Use Advance for this Invoice", key="chk_use_adv")
            if use_adv:
                advance_adj_amount = st.number_input("Amount to use", min_value=0.0, max_value=avail_adv, value=avail_adv, format="%.2f", key="inp_adv_use")
    # --- END ADDED ---
    
    date = st.date_input("Date", datetime.now())
    
    # --- UPDATED: Tracking Number Logic for Sales (Rule 1) ---
    tracking_number = None
    # NEW TRACKING METADATA INITIALIZATION
    product_received = False
    invoice_sent = False
    amount_paid_display = 0.0 
    balance_remaining_display = 0.0
    
    use_inv_tracking = st.checkbox("Use Tracking Number (Invoice Sent)", key="track_inv_check") # UX: added helper text
    emi_plan = None # Initialize EMI plan

    if use_inv_tracking:
        col_t1, col_t2 = st.columns([3, 1])
        if col_t2.button("Auto-generate", key="track_inv_btn"):
            st.session_state.inv_tracking_val = get_next_tracking_number("INV", date, profile_id)
        
        tracking_number = col_t1.text_input("Tracking Number", value=st.session_state.inv_tracking_val, key="track_inv_input")
        
        # --- NEW UI FIELDS (Rule 1) ---
        st.markdown("---")
        st.subheader("Invoice/Tracking Status")
        
        # Read-only fields (Rule 1) - REMOVED KEY ARGUMENTS
        st.metric("Amount Paid (₹)", f"₹{amount_paid_display:,.2f}", delta="0.00", delta_color="off") 
        st.metric("Balance Remaining (₹)", f"₹{balance_remaining_display:,.2f}")
        
        col_trk1, col_trk2 = st.columns(2)
        # Checkbox 1 (Rule 1) - renamed for sales context
        product_received = col_trk1.checkbox("Product delivered", value=True, key="product_received_check_sale", help="Check when the goods/service are delivered to the customer.")
        # Checkbox 2 (Rule 1) - renamed for sales context
        invoice_sent = col_trk2.checkbox("Invoice sent (to Customer)", value=True, key="invoice_sent_check_sale") 
        
        st.caption("Product delivered: check when goods are delivered. Amount paid updates when payments are recorded.") # Rule 6, changed text
        st.markdown("---")
        
        # --- Rule 1: EMI Section ---
        with st.expander("EMI / Installment Plan (optional)", expanded=False):
            use_emi = st.checkbox("Use EMI / Installments", key="use_emi_sale")
            if use_emi:
                st.info("The EMI schedule will be based on the final calculated invoice total.")
                
                # Estimate total amount based on items entered so far
                total_from_items = sum(item['Amount'] for item in st.session_state.invoice_items)
                st.write(f"Total Items Subtotal: **₹{total_from_items:,.2f}**")
                
                col_emi_1, col_emi_2 = st.columns(2)
                installments = col_emi_1.number_input("Number of Installments (N)", min_value=1, value=3, step=1, key="num_install_sale")
                frequency = col_emi_2.selectbox("Installment Frequency", ["Monthly", "Weekly"], key="freq_sale")
                
                first_date = st.date_input("First Installment Date", datetime.now().date(), key="first_date_sale")
                
                # Optional Installment Amount Override
                install_amount_override = st.number_input("Installment Amount (Optional Override)", min_value=0.0, format="%.2f", key="amt_override_sale")
                
                if st.button("Calculate EMI Schedule", key="calc_emi_sale"):
                     # Store parameters temporarily
                     st.session_state.emi_params_sale = {
                         'installments': installments, 'frequency': frequency, 'first_date': first_date.strftime('%Y-%m-%d'),
                         'amount_override': install_amount_override
                     }
                
                if st.session_state.get('emi_params_sale'):
                     st.info("EMI schedule ready to be created upon transaction record.")
                     
        
        # --- End EMI Section ---
        # --- END NEW UI FIELDS ---
        
    # --- END UPDATED ---
    
    default_accounts = [acc for acc, type in ACCOUNT_TYPES.items() if type in ['Income']]
    custom_options = [acc['name'] for acc in custom_accounts if acc['type'] == 'Income']
    account_options = default_accounts + custom_options + [CREATE_NEW_ACCOUNT_OPTION]
    account = st.selectbox("Income Account (e.g., Sales)", account_options)
    
    new_acc_name = ""
    new_acc_type = ""
    if account == CREATE_NEW_ACCOUNT_OPTION:
        st.info("Define your new income account below. It will be saved.")
        new_acc_name = st.text_input("New Account Name")
        new_acc_type = "Income" # Force type
        st.write(f"Account Type will be: {new_acc_type}")

    # --- MODIFIED: Added EMI/Advance ---
    payment_options = ["On Credit (Receivable)", "Cash", "Bank Transfer / NEFT / RTGS", "Check", "UPI", "Card Payment", "Wallet (PayTM, Amazon Pay)", "EMI (Installments)", "Advance", "Customer Credit", "Vendor Credit", "Credit Note Adjustment"] # Added Credit types
    payment_mode = st.selectbox("Payment Mode", payment_options)

    # Helper Text
    # Added "Advance" to the credit mode list as it's partial credit/liability adjustment
    is_credit_mode = payment_mode in ["On Credit (Receivable)", "EMI (Installments)", "Customer Credit", "Vendor Credit", "Credit Note Adjustment", "Advance"]
    if is_credit_mode:
        st.caption("On Credit/Deferred Payment: Capital is not affected now.")

    # Variables for new modes
    payment_plan = None
    advance_amount = 0.0

    if payment_mode == "EMI (Installments)":
        # Note: The actual EMI setup is handled in the tracking section now, but we keep this flag to force credit mode logic.
        st.caption("If using a tracking number, set up the full EMI plan there. Otherwise, this is treated as a generic credit sale.")
        
        # Check if tracking is used, if so, disable manual EMI inputs here
        if use_inv_tracking and st.session_state.get('use_emi_sale'):
            st.info("EMI details will be pulled from the Tracking section.")
            # We skip filling manual fields here, as the payment_mode already flags it as credit.
        else:
             # Fallback/Manual Installment description if no tracking/schedule planned
             col_emi_1, col_emi_2, col_emi_3 = st.columns(3)
             installments = col_emi_1.number_input("No. of Installments (Desc only)", min_value=2, value=3, step=1, key="desc_installments")
             freq = col_emi_2.selectbox("Frequency (Desc only)", ["Monthly", "Weekly", "Daily"], key="desc_freq")
             start_date = col_emi_3.date_input("First Installment Date (Desc only)", datetime.now(), key="desc_start_date")
             # This payment_plan structure is the old, basic structure for narration only
             payment_plan = {
                 "installments": installments,
                 "frequency": freq,
                 "start_date": start_date.strftime('%Y-%m-%d'),
                 "installments_paid": 0
             }
    
    elif payment_mode == "Advance":
        st.caption("Record an advance payment. The remaining balance will be recorded as Receivable.")
        advance_amount = st.number_input("Advance Received (₹)", min_value=0.0, format="%.2f")

    narration = st.text_input("Narration (Particulars)", placeholder="e.g., Goods sold to [Buyer Name]")

    # --- REPLACED DATA EDITOR WITH "ADD ITEM" LOGIC ---
    st.markdown("---")
    st.subheader("Invoice Items")
    
    total_base_amount = 0.0

    if not st.session_state.invoice_items:
        st.info("No items added yet.")
    
    # --- Callback for remove button ---
    def remove_item_callback(index_to_remove):
        if 0 <= index_to_remove < len(st.session_state.invoice_items):
            st.session_state.invoice_items.pop(index_to_remove)
        else:
            st.warning(f"Error: Could not remove item at index {index_to_remove}.")

    # Display headers for the list of items
    col1_h, col2_h, col3_h, col4_h, col5_h = st.columns([3, 1, 1, 1, 1])
    col1_h.markdown("Description")
    col2_h.markdown("Qty")
    col3_h.markdown("Rate")
    col4_h.markdown("Amount")
    col5_h.markdown("Action")

    # Display each item in the list
    for i, item in enumerate(st.session_state.invoice_items):
        col1, col2, col3, col4, col5 = st.columns([3, 1, 1, 1, 1])
        col1.write(item["Description"])
        col2.write(item["Quantity"])
        col3.write(f"₹{item['Rate']:,.2f}")
        col4.write(f"₹{item['Amount']:,.2f}")
        col5.button("Remove", key=f"remove_{i}", on_click=remove_item_callback, args=(i,))
        total_base_amount += item["Amount"]
    
    st.markdown("---")
    
    # Inputs for new item
    st.write("Add New Item")
    col1_in, col2_in, col3_in = st.columns([3, 1, 1])
    col1_in.text_input("Item Description", key="new_item_desc")
    col2_in.number_input("Quantity", min_value=1, step=1, key="new_item_qty")
    col3_in.number_input("Rate", min_value=0.0, format="%.2f", key="new_item_rate")
    
    st.button("Add Item", on_click=add_item_callback, use_container_width=True)
    
    # Display the total
    st.metric("Items Subtotal (before discount/tax)", f"₹{total_base_amount:,.2f}")
    st.markdown("---")
    # --- END OF "ADD ITEM" BLOCK ---
    
    add_discount = st.checkbox("Add Discount?")
    discount_value = 0.0
    discount_type = "Fixed (₹)"
    if add_discount:
        col_disc_1, col_disc_2 = st.columns(2)
        discount_type = col_disc_1.radio("Discount Type", ["Fixed (₹)", "Percentage (%)"])
        discount_value = col_disc_2.number_input("Discount Value", min_value=0.0, format="%.2f")

    add_gst = st.checkbox("Add GST?")
    gst_rate_input = 0.0
    if add_gst:
        gst_rate_input = st.number_input("GST Rate (%)", min_value=0.0, format="%.2f")

    if st.button("Record Sales Invoice", use_container_width=True):
        if not buyer_name:
            st.error("Buyer Name is required.")
            return

        # --- VALIDATE ITEMS ---
        valid_items = st.session_state.invoice_items
        if not valid_items:
            st.error("Please add at least one item to the invoice.")
            return
        
        # --- AGGREGATE DATA FROM ITEMS ---
        base_amount = sum(item['Amount'] for item in valid_items)
        qty = sum(item['Quantity'] for item in valid_items)
        description = ", ".join(item['Description'] for item in valid_items)
        # --- END AGGREGATION ---

        if base_amount <= 0:
            st.error("Total Amount must be greater than 0.")
            return
        
        # --- END VALIDATION ---

        final_account_name = account
        if account == CREATE_NEW_ACCOUNT_OPTION:
            if not new_acc_name:
                st.error("Please provide a name for the new account.")
                return
            
            # Rule 1 & 6: Initialize list if missing
            if profile_id not in st.session_state.custom_accounts:
                st.session_state.custom_accounts[profile_id] = []
                
            # Rule 4: Unify account-name matching (case-insensitive and strip whitespace)
            cleaned_new_name = new_acc_name.strip()
            is_duplicate = any(acc['name'].strip().lower() == cleaned_new_name.lower() for acc in st.session_state.custom_accounts[profile_id])
            
            if is_duplicate:
                st.error(f"Account '{new_acc_name}' already exists for this profile.")
                return
            
            try: # Rule 5: Safety check for save_data
                # Rule 1: Save the stripped name
                st.session_state.custom_accounts[profile_id].append({"name": cleaned_new_name, "type": new_acc_type})
                
                # Rule 2: Persist changes immediately
                save_data(CUSTOM_ACCOUNTS_FILE, st.session_state.custom_accounts)
                
                final_account_name = cleaned_new_name
                st.success(f"New account '{new_acc_name}' created and selected! Refreshing options...")
                
                # Rule 2 & 3: Rerunning forces the picker to reload with the new account
                st.rerun() 
            except Exception as e:
                st.error(f"Failed to save new account: {e}")
                return # Block transaction recording if account saving failed.


        discount_amount = 0.0
        if add_discount:
            if discount_type == "Percentage (%)":
                discount_amount = base_amount * (discount_value / 100)
            else: 
                discount_amount = discount_value

        sgst_rate = (gst_rate_input / 2) if add_gst else 0.0
        cgst_rate = (gst_rate_input / 2) if add_gst else 0.0
        
        final_narration = f"Sold to {buyer_name}. {narration}"

        # --- Prepare data for Download ---
        taxable_amount = base_amount - discount_amount
        sgst_amount = taxable_amount * (sgst_rate / 100)
        cgst_amount = taxable_amount * (cgst_rate / 100)
        total_amount = taxable_amount + sgst_amount + cgst_amount

        # --- ERROR CHECK FOR ADVANCE ---
        if payment_mode == "Advance" and advance_amount > total_amount:
            st.error(f"Advance amount ({advance_amount}) cannot exceed total invoice amount ({total_amount}).")
            return
        
        # --- DUPLICATION CHECK ---
        if tracking_number:
            journal_df = st.session_state.journals.get(profile_id, pd.DataFrame())
            if not journal_df.empty and 'tracking_number' in journal_df.columns:
                # Check if tracking number exists
                if tracking_number in journal_df['tracking_number'].dropna().astype(str).values:
                    st.error(f"Tracking number already used. Please change or auto-generate.")
                    return
        # --- END CHECK ---
        
        # --- NEW TRACKING METADATA & EMI LOGIC (Rule 1, 2) ---
        adv_used_val = advance_adj_amount if use_adv else 0.0
        
        # Calculate initial payment amount (Advance or Direct Cash Sale)
        initial_paid = 0.0
        balance_init = total_amount
        
        # --- EMI Schedule Generation (Sales) ---
        emi_plan = None
        if use_inv_tracking and st.session_state.get('use_emi_sale') and st.session_state.get('emi_params_sale'):
             emi_params = st.session_state.get('emi_params_sale')
             
             # Calculate net due (Total amount - Initial advance/adjustment)
             net_due = total_amount - adv_used_val 

             emi_plan = generate_emi_schedule(
                 total_amount, 
                 emi_params['installments'], 
                 emi_params['frequency'], 
                 datetime.strptime(emi_params['first_date'], '%Y-%m-%d').date(),
                 emi_params['amount_override'],
                 advance_paid=adv_used_val
             )
             
             if 'error' in emi_plan:
                 st.error(f"EMI Setup Error: {emi_plan['error']}")
                 return
             st.session_state.emi_params_sale = None # Clear params after successful use
             
             # Set payment mode to 'On Credit' or similar if EMI is used and payment is deferred
             if payment_mode not in ["On Credit (Receivable)", "EMI (Installments)"]:
                 st.info("Payment mode set to 'On Credit (Receivable)' to track EMI schedule.")
                 # Note: The journal logic relies on the credit mode flag
                 
             # Since EMI is used, payment is credit based on schedule. Initial paid is only adv used.
             initial_paid = adv_used_val
             balance_init = net_due
        
        # --- Non-EMI Initial Payment Logic ---
        elif payment_mode == "Cash" or payment_mode not in ["On Credit (Receivable)", "EMI (Installments)", "Customer Credit", "Advance"]:
             # Direct Cash/Bank Sale (or other full payment modes like UPI, Card)
             initial_paid = total_amount
             balance_init = 0.0
        elif payment_mode == "Advance":
             # Advance mode specified by input field
             initial_paid = advance_amount 
             balance_init = total_amount - advance_amount
        # Note: If payment_mode is Credit/EMI, initial_paid remains 0.0 and balance is full amount (total_amount)
        
        # If advance was used *as an adjustment* (adv_used_val), that is also initial payment
        if payment_mode != "Advance" and not emi_plan: # Avoid double counting advance if advance mode was selected
             initial_paid += adv_used_val
             balance_init = total_amount - initial_paid
        
        # Ensure balance doesn't go negative if advance adjustment over-covered it
        balance_init = max(0.0, balance_init)
        
        # If EMI plan was created, override initial tracking state based on calculated EMI balance
        if emi_plan:
            initial_paid = adv_used_val # Initial cash paid is only the advance used
            balance_init = emi_plan['remaining_balance']


        tracking_metadata = {
            "product_received": product_received if use_inv_tracking else False,
            "invoice_sent": invoice_sent if use_inv_tracking else False,
            "amount_paid": initial_paid,
            "balance_remaining": balance_init,
            "invoice_type": "sale", # Rule 6
            "invoice_received": False, # Rule 6: Sale Invoice not 'received' by us
            "invoice_total": total_amount, # Rule 6
            "balance": balance_init, # Rule 6 alias
            "payment_plan": json.dumps(emi_plan) if emi_plan else None # Rule 2: Save EMI plan
        }
        
        # If not using tracking number, zero out the relevant metadata
        if not use_inv_tracking:
            tracking_metadata = {"product_received": False, "invoice_sent": False, "amount_paid": 0.0, "balance_remaining": 0.0, "invoice_type": None, "invoice_received": False, "invoice_total": 0.0, "balance": 0.0, "payment_plan": None}

        # --- END NEW TRACKING METADATA & EMI LOGIC ---
        
        # Must pass payment_plan as a raw value (not unpacked from **tracking_metadata) if it's explicitly generated
        add_transaction(profile_id, date, final_account_name, base_amount, qty, sgst_rate, cgst_rate, description, final_narration, payment_mode, discount_amount, 
                        tracking_number=tracking_number, advance_amount=advance_amount, party_name=buyer_name, 
                        advance_amount_used=adv_used_val, customer_name_adv=buyer_name, **tracking_metadata) # Pass new metadata
        
        # Reset Temp Tracking
        st.session_state.inv_tracking_val = ""
        
        # --- RESET ITEMS LIST ---
        st.session_state.invoice_items = [] # Reset to empty list
        
        st.session_state.transaction_message = "Sales Invoice recorded successfully!"
        st.rerun()

# --- End New Billing Pages ---

def render_edit_transaction_form():
    
    st.title("✍️ Edit Transaction")
    profile_id = st.session_state.logged_in_profile_id 
    journal_df = st.session_state.journals[profile_id]
    tx_id = st.session_state.edit_tx_id
    tx_data = journal_df[journal_df['Transaction ID'] == tx_id]
    
    if tx_data.empty:
        st.error("Transaction not found or already deleted.")
        st.session_state.edit_tx_id = None 
        st.rerun()
        return 
    
    main_entries = tx_data[~tx_data['Account'].str.contains('GST|Cash|Bank|Debtors|Creditors|Owner|Discount', regex=True, na=False)]
    if main_entries.empty:
        
        st.warning("Could not clearly identify the main account for this transaction. Displaying first row.")
        main_entry = tx_data.iloc[0] 
    else:
        main_entry = main_entries.iloc[0]

    date_val = main_entry['Date'].date()
    account_val = main_entry['Account']
    base_amount_val = main_entry['Debit'] if main_entry['Debit'] > 0 else main_entry['Credit']
    narration_val = main_entry.get('Narration', '')
    qty_val = main_entry.get('Qty')
    
    discount_entry = tx_data[tx_data['Account'].isin(['Discount Allowed', 'Discount Received'])]
    discount_amount_val = discount_entry.iloc[0]['Debit'] if not discount_entry.empty and discount_entry.iloc[0]['Debit'] > 0 else (discount_entry.iloc[0]['Credit'] if not discount_entry.empty else 0.0)

    sgst_entry = tx_data[tx_data['Account'].str.contains('SGST', na=False)] 
    cgst_entry = tx_data[tx_data['Account'].str.contains('CGST', na=False)] 

    taxable_amount_for_gst = base_amount_val - discount_amount_val
    sgst_amount_val = sgst_entry.iloc[0]['Debit'] if not sgst_entry.empty and sgst_entry.iloc[0]['Debit'] > 0 else (sgst_entry.iloc[0]['Credit'] if not sgst_entry.empty else 0.0)
    cgst_amount_val = cgst_entry.iloc[0]['Debit'] if not cgst_entry.empty and cgst_entry.iloc[0]['Debit'] > 0 else (cgst_entry.iloc[0]['Credit'] if not cgst_entry.empty else 0.0)
        
    gst_rate_val = 0.0
    if taxable_amount_for_gst > 0:
         
         gst_single_tax_amount = max(sgst_amount_val, cgst_amount_val)
         if gst_single_tax_amount > 0:
              gst_rate_val = (gst_single_tax_amount / taxable_amount_for_gst * 100) * 2
              
    # --- NEW: Extract existing tracking metadata for re-submission (Rule 6) ---
    product_received_val = main_entry.get('product_received', False)
    invoice_sent_val = main_entry.get('invoice_sent', False)
    amount_paid_val = main_entry.get('amount_paid', 0.0)
    
    # Extract Rule 6 metadata to preserve
    invoice_type_val = main_entry.get('invoice_type')
    invoice_received_val = main_entry.get('invoice_received', False)
    invoice_total_val = main_entry.get('invoice_total', 0.0)
    balance_val = main_entry.get('balance', 0.0)
    payment_plan_val = main_entry.get('payment_plan')
    # --- END NEW ---

    with st.form("edit_form"):
        st.write(f"Editing Transaction for: {account_val} on {date_val.strftime('%Y-%m-%d')}")
        new_date = st.date_input("Date", value=date_val)
        new_narration = st.text_input("Narration (Particulars)", value=narration_val if pd.notna(narration_val) else "") 

        final_amount = base_amount_val
        final_qty = qty_val if pd.notna(qty_val) else 1 
    
        is_item_based = pd.notna(qty_val) and qty_val > 1

        if is_item_based:
            st.info("Editing an item-based transaction.")
            c_qty, c_rate = st.columns(2)
            new_qty = c_qty.number_input("Quantity", value=int(final_qty), min_value=1, step=1)
            original_rate = base_amount_val / final_qty if final_qty > 0 else 0
            new_rate = c_rate.number_input("Rate / Item (₹)", value=original_rate, min_value=0.0, format="%.2f") 
            final_amount = new_qty * new_rate
            final_qty = new_qty
        else:
            # FIX 2: Set min_value to 0.0 to allow zero-amount entries
            final_amount = st.number_input("Amount (₹) (before tax)", value=base_amount_val, min_value=0.0, format="%.2f") 
            final_qty = 1 

        new_discount_amount = st.number_input("Discount Amount (₹)", value=discount_amount_val, min_value=0.0, format="%.2f")
        new_gst_rate = st.number_input("GST Rate (%)", value=gst_rate_val, min_value=0.0, format="%.2f")
        
        # --- NEW: Display and allow modification of tracking fields (Rule 5) ---
        if tracking_number_val:
            st.markdown("---")
            st.subheader("Tracking Status (ReadOnly)")
            st.write(f"Tracking Number: **{tracking_number_val}** (Cannot be changed)")
            st.metric("Amount Paid (₹)", f"₹{amount_paid_val:,.2f}", delta="0.00", delta_color="off")
            st.metric("Balance Remaining (₹)", f"₹{balance_val:,.2f}") # Use 'balance' alias
            
            col_trk1, col_trk2 = st.columns(2)
            product_received_val = col_trk1.checkbox("Product received", value=product_received_val, key="edit_product_received")
            invoice_sent_val = col_trk2.checkbox("Invoice sent", value=invoice_sent_val, key="edit_invoice_sent")
            st.caption("These checkboxes will be updated on saving.")
        # --- END NEW ---

        
        col1, col2 = st.columns(2)
        if col1.form_submit_button("Update Transaction"):
            
            # Since the structure might change, we delete old entries and re-add.
            st.session_state.journals[profile_id] = journal_df[journal_df['Transaction ID'] != tx_id]
                        
            # Pass original payment mode if retrievable, default to Cash.
            # However, for simplicity in an edit, we pass Cash, but ensure tracking data is preserved.
            
            add_transaction(profile_id, new_date, account_val, final_amount, final_qty,
                            new_gst_rate/2, new_gst_rate/2,
                            main_entry.get('Description', ''), 
                            new_narration,
                            "Cash", # Defaulting payment mode for general journal edit simplicity
                            new_discount_amount,
                            transaction_id=tx_id,
                            tracking_number=tracking_number_val,
                            # Preserve the tracking metadata status (Rule 6)
                            product_received=product_received_val,
                            invoice_sent=invoice_sent_val,
                            amount_paid=amount_paid_val,
                            balance_remaining=balance_val,
                            invoice_type=invoice_type_val,
                            invoice_received=invoice_received_val,
                            invoice_total=invoice_total_val,
                            balance=balance_val,
                            payment_plan=payment_plan_val # Preserve existing payment plan
                            ) 
            st.session_state.edit_tx_id = None
            st.session_state.transaction_message = "Transaction updated successfully!"
            st.rerun()
        
        if col2.form_submit_button("Cancel"):
            st.session_state.edit_tx_id = None
            st.rerun()

def is_invoice_transaction(tx_df):
    """Rule 1: Checks if the transaction has invoice-specific metadata."""
    if tx_df.empty:
        return False
        
    # Check if any row has the specific metadata keys set (Rule 8: handles missing keys gracefully)
    has_invoice_type = 'invoice_type' in tx_df.columns and pd.notna(tx_df['invoice_type'].iloc[0])
    has_invoice_received = 'invoice_received' in tx_df.columns and tx_df['invoice_received'].iloc[0] == True
    
    # Rule 1: Treat as invoice if invoice_type is sales/purchase or invoice_received is True
    return has_invoice_received or (has_invoice_type and tx_df['invoice_type'].iloc[0] in ['purchase', 'sale'])


def render_journal_entries():
    
    st.markdown("---")
    st.header("📖 Journal Entries")
    profile_id = st.session_state.logged_in_profile_id 
    journal_df = st.session_state.journals.get(profile_id, pd.DataFrame())

    if journal_df.empty:
        st.warning("No transactions for this profile.")
        return
        
    # Get unique transaction IDs and master tracking numbers
    # Filter only master transactions (non-payment, non-advance uses of tracking_number)
    master_tx_df = journal_df[pd.notna(journal_df['Transaction ID']) & pd.isna(journal_df['master_tracking'])].copy()
    
    # Sort: Invoices received (purchase) at top, then newest date first (Rule 4)
    master_tx_df.sort_values(by=['invoice_received', 'Date'], ascending=[False, False], inplace=True)
    unique_master_tx_ids = master_tx_df['Transaction ID'].unique()
    
    # Iterate with an index for Sr. No.
    for i, tx_id in enumerate(unique_master_tx_ids, 1): # Start numbering from 1
        # Initialize payment_plan to None at the start of the loop (FIX)
        payment_plan = None
        
        # Get the master transaction entries
        tx_df = journal_df[journal_df['Transaction ID'] == tx_id].sort_values(by='Debit', ascending=False)
        
        # Get any related payment entries (Rule 5: Group payments under the master transaction)
        tx_tracking_num = tx_df['tracking_number'].iloc[0] if pd.notna(tx_df['tracking_number'].iloc[0]) else None
        
        # Find payments that reference this specific master transaction's tracking number
        payment_tx_df = journal_df[journal_df['master_tracking'] == tx_tracking_num].sort_values(by='Date', ascending=True)
        
        # --- Rule 2: Check if this is an invoice transaction with balance due ---
        is_invoice = is_invoice_transaction(tx_df)
        balance_due = tx_df['balance'].iloc[0] if is_invoice and 'balance' in tx_df.columns and pd.notna(tx_df['balance'].iloc[0]) else 0.0
        
        with st.container(border=True):
            
            # --- Rule 5: Show status at top ---
            tracking_num = tx_df['tracking_number'].iloc[0] if 'tracking_number' in tx_df.columns and pd.notna(tx_df['tracking_number'].iloc[0]) else None
            
            if tracking_num:
                 # Safely extract boolean/numeric fields
                 product_received = tx_df['product_received'].iloc[0] if 'product_received' in tx_df.columns and pd.notna(tx_df['product_received'].iloc[0]) else False
                 amount_paid = tx_df['amount_paid'].iloc[0] if 'amount_paid' in tx_df.columns and pd.notna(tx_df['amount_paid'].iloc[0]) else 0.0
                 balance_remaining = balance_due # Use sanitized balance due from above
                 invoice_sent = tx_df['invoice_sent'].iloc[0] if 'invoice_sent' in tx_df.columns and pd.notna(tx_df['invoice_sent'].iloc[0]) else False
                 invoice_received = tx_df['invoice_received'].iloc[0] if 'invoice_received' in tx_df.columns and pd.notna(tx_df['invoice_received'].iloc[0]) else False
                 
                 # Rule 5: Get payment plan for summary
                 payment_plan_raw = tx_df['payment_plan'].iloc[0]
                 payment_plan = json.loads(payment_plan_raw) if pd.notna(payment_plan_raw) and payment_plan_raw else None

                 # Status determination logic (Rule 4)
                 status_text = "PAID" if balance_remaining < 0.01 else (f"PARTIAL (Bal: ₹{balance_remaining:,.2f})" if amount_paid > 0 else "UNPAID")
                 
                 # Show EMI summary if applicable (Rule 5)
                 emi_summary = ""
                 if payment_plan and payment_plan.get('type') == 'EMI':
                     paid_inst = payment_plan.get('paid_installments', 0)
                     total_inst = payment_plan.get('installments', 0)
                     emi_summary = f" (EMI: {paid_inst}/{total_inst} paid)"
                 
                 invoice_type_label = "PURCHASE INVOICE RECEIVED" if invoice_received else "SALES INVOICE SENT"

                 st.markdown(f"**Tracking: {tracking_num}** ({invoice_type_label}) | **Status: {status_text}{emi_summary}**")
                 st.markdown(f"Paid: ₹{amount_paid:,.2f} | Balance: ₹{balance_remaining:,.2f} | Product Received: {'Yes' if product_received else 'No'} | Inv. Sent: {'Yes' if invoice_sent else 'No'}")
                 st.markdown("---")
            # --- End status at top ---
            
            b_col1, b_col2 = st.columns([8, 2])
            
            entry_date = pd.to_datetime(tx_df['Date'].iloc[0])
            # Display Sr. No. along with Date
            b_col1.markdown(f"Sr. No.: {i} | Date: {entry_date.strftime('%d %b %Y')}")
            btn_col1, btn_col2 = b_col2.columns(2)
            if btn_col1.button("Edit", key=f"edit_{tx_id}", use_container_width=True):
                st.session_state.edit_tx_id = tx_id
                st.rerun()
            if btn_col2.button("Delete", key=f"del_{tx_id}", use_container_width=True):
                # Delete master transaction and all linked payments
                linked_tracking = tx_df['tracking_number'].iloc[0] if pd.notna(tx_df['tracking_number'].iloc[0]) else tx_id
                st.session_state.journals[profile_id] = journal_df[
                    (journal_df['Transaction ID'] != tx_id) & 
                    (journal_df['master_tracking'] != linked_tracking) # Use tracking number to find linked payments (Rule 5)
                ]
                save_journals()
                st.session_state.transaction_message = "Invoice and linked payments deleted."
                st.rerun()
            
            render_journal_table(tx_df)

            # Rule 5: Show linked payments
            if not payment_tx_df.empty:
                st.markdown(f"**Linked Payments/Receipts ({len(payment_tx_df['Transaction ID'].unique())} entries):**")
                
                # Group by actual payment Transaction ID and render each payment entry
                for payment_tx_id in payment_tx_df['Transaction ID'].unique():
                    payment_entry_df = payment_tx_df[payment_tx_df['Transaction ID'] == payment_tx_id]
                    with st.expander(f"Payment on {pd.to_datetime(payment_entry_df['Date'].iloc[0]).strftime('%d %b %Y')}", expanded=False):
                         render_journal_table(payment_entry_df, is_payment=True)
            
            # --- Rule 3: Allow marking installments paid from here ---
            # Show controls only if it is an invoice with a balance due (Rule 2)
            if is_invoice and balance_due > 0.01:
                # Rule 3: Show EMI controls only if payment_plan exists and is EMI
                if payment_plan and payment_plan.get('type') == 'EMI':
                    st.markdown("---")
                    st.subheader("Installment Schedule")
                    
                    schedule = payment_plan['schedule']
                    for index, installment in enumerate(schedule):
                        due_date = installment['due_date']
                        amount = installment['amount']
                        paid = installment['paid']
                        
                        col_sch_1, col_sch_2, col_sch_3 = st.columns([1.5, 1, 1.5])
                        col_sch_1.write(f"Inst. {index + 1}: Due {due_date}")
                        col_sch_2.write(f"Amount: ₹{amount:,.2f}")
                        
                        if paid:
                            col_sch_3.success(f"PAID ({installment['paid_date']})")
                        else:
                            # Rule 3: Show button only if installment is NOT paid
                            # Determine settle verb based on invoice type
                            settle_verb = "Pay" if invoice_received else "Receive" 
                            
                            if col_sch_3.button(f"{settle_verb} Inst. (₹{amount:,.2f})", key=f"mark_emi_{tx_id}_{index}", use_container_width=True):
                                # Mark installment paid and trigger payment journal entry
                                mark_bill_paid_callback(tx_id, "Bank", amount_to_pay=amount, is_installment=True, schedule_index=index)
                                st.rerun()
                
                # Rule 2: Show generic paid button if it's a non-EMI invoice with balance due
                elif payment_plan is None:
                    st.markdown("---")
                    st.subheader("Record Payment")
                    
                    # Determine settle verb and default payment amount
                    settle_verb = "Pay" if tx_df['invoice_received'].iloc[0] else "Receive"
                    payment_options = ["Cash", "Bank"] # Use cash/bank for real settlement
                    
                    payment_method = st.selectbox(f"{settle_verb} via:", payment_options, key=f"pay_method_{tx_id}")
                    
                    # Full/Partial Payment Option
                    pay_amt_input = st.number_input("Amount", value=float(balance_due), max_value=float(balance_due), key=f"amt_{tx_id}")
                    
                    if st.button(f"Record {settle_verb}ment", key=f"pay_{tx_id}", type="primary"):
                         mark_bill_paid_callback(tx_id, payment_method, amount_to_pay=pay_amt_input)
                         st.rerun()
            # --- End Installment/Payment UI ---


def render_journal_table(tx_df, is_payment=False):
    
    st.markdown("""<style>.journal-table{width:100%;border-collapse:collapse;margin-top:10px;}.journal-table td,.journal-table th{padding:4px 8px;text-align:left;}.journal-table th{border-bottom:1px solid #444;}.credit-entry{padding-left:25px !important;}.right-align{text-align:right;}.narration{font-style:italic;color:#888;padding-top:5px;}.payment-entry{font-size:0.9em;}</style>""", unsafe_allow_html=True)
    
    table_class = "journal-table payment-entry" if is_payment else "journal-table"
    
    # Start HTML table structure (Rule: closing the table)
    table_html = f"<table class='{table_class}'><tbody><tr><th>Particulars</th><th class='right-align'>Debit (₹)</th><th class='right-align'>Credit (₹)</th></tr>"
    
    for _, row in tx_df[tx_df['Debit'] > 0].iterrows(): table_html += f"<tr><td>{row['Account']} A/c Dr.</td><td class='right-align'>{row['Debit']:,.2f}</td><td class='right-align'></td></tr>"
    for _, row in tx_df[tx_df['Credit'] > 0].iterrows(): table_html += f"<tr><td class='credit-entry'>To {row['Account']} A/c</td><td class='right-align'></td><td class='right-align'>{row['Credit']:,.2f}</td></tr>"
    
    narration = tx_df['Narration'].iloc[0] if 'Narration' in tx_df.columns and pd.notna(tx_df['Narration'].iloc[0]) else None
    
    # --- MODIFIED: Show Tracking Number in Journal ---
    tracking_num = tx_df['tracking_number'].iloc[0] if 'tracking_number' in tx_df.columns and pd.notna(tx_df['tracking_number'].iloc[0]) else None
    master_tracking_num = tx_df['master_tracking'].iloc[0] if 'master_tracking' in tx_df.columns and pd.notna(tx_df['master_tracking'].iloc[0]) else None

    extra_info = ""
    if narration: extra_info += f"({narration}) "
    if tracking_num: extra_info += f"[Ref/Track: {tracking_num}]"
    if master_tracking_num: extra_info += f"[Master Track: {master_tracking_num}]"
    
    table_html += f"<tr><td class='narration' colspan='3'>{extra_info}</td></tr>"
    
    # --- Rule 5: Hide duplicate tracking status when rendering payments ---
    if not is_payment and tracking_num and not master_tracking_num:
        # Only display metadata on the master transaction card
        product_received = tx_df['product_received'].iloc[0] if 'product_received' in tx_df.columns and pd.notna(tx_df['product_received'].iloc[0]) else False
        amount_paid = tx_df['amount_paid'].iloc[0] if 'amount_paid' in tx_df.columns and pd.notna(tx_df['amount_paid'].iloc[0]) else 0.0
        balance_remaining = tx_df['balance'].iloc[0] if 'balance' in tx_df.columns and pd.notna(tx_df['balance'].iloc[0]) else 0.0
        invoice_sent = tx_df['invoice_sent'].iloc[0] if 'invoice_sent' in tx_df.columns and pd.notna(tx_df['invoice_sent'].iloc[0]) else False
        invoice_received = tx_df['invoice_received'].iloc[0] if 'invoice_received' in tx_df.columns and pd.notna(tx_df['invoice_received'].iloc[0]) else False
        payment_plan_raw = tx_df['payment_plan'].iloc[0]
        payment_plan = json.loads(payment_plan_raw) if pd.notna(payment_plan_raw) and payment_plan_raw else None

        emi_info = ""
        if payment_plan and payment_plan.get('type') == 'EMI':
            paid_inst = payment_plan.get('paid_installments', 0)
            total_inst = payment_plan.get('installments', 0)
            emi_info = f"<li>EMI Status: {paid_inst}/{total_inst} installments paid (Avg Amt: ₹{payment_plan.get('installment_amount', 0):,.2f})</li>"

    # --- END NEW ---
    
    table_html += "</tbody></table>" # Explicitly close <tbody> and </table>
    st.markdown(table_html, unsafe_allow_html=True)

def render_financial_summary():
    
    st.title("📊 Financial Statements")
    profile_id = st.session_state.logged_in_profile_id 
    journal_df = st.session_state.journals.get(profile_id, pd.DataFrame())

    if journal_df.empty:
        st.warning("No transactions to generate statements.")
        return

    def create_account_df(data, is_total=False):
        if not data:
             # Return DataFrame with correct columns even if empty
             return pd.DataFrame({'Sr. No.': [], 'Particulars': [], 'Amount (₹)': []})
        
        # Add Sr. No. if data is present
        df = pd.DataFrame(data, columns=["Particulars", "Amount (₹)"])
        df.insert(0, "Sr. No.", range(1, 1 + len(df)))

        if is_total:
             df["Particulars"] = df["Particulars"].apply(lambda x: f"{x}")
             df["Sr. No."] = "" # Clear Sr. No. for total row
        return df

    sales_accounts = ['Sales']
    purchases_accounts = ['Purchases']
    total_sales = journal_df[journal_df['Account'].isin(sales_accounts)]['Credit'].sum()
    total_purchases = journal_df[journal_df['Account'].isin(purchases_accounts)]['Debit'].sum()
    
    trading_debits = total_purchases
    trading_credits = total_sales
    gross_profit = max(0, trading_credits - trading_debits)
    gross_loss = max(0, trading_debits - trading_credits)

    indirect_expenses_df = journal_df[(journal_df['Type'] == 'Expense') & (~journal_df['Account'].isin(purchases_accounts))]
    indirect_incomes_df = journal_df[(journal_df['Type'] == 'Income') & (~journal_df['Account'].isin(sales_accounts))]
    total_indirect_expenses = indirect_expenses_df.groupby('Account')['Debit'].sum()
    total_indirect_incomes = indirect_incomes_df.groupby('Account')['Credit'].sum()

    pl_debits = total_indirect_expenses.sum() + gross_loss
    pl_credits = total_indirect_incomes.sum() + gross_profit
    net_profit = max(0, pl_credits - pl_debits)
    net_loss = max(0, pl_debits - pl_credits)
    
    # Rule 2 calculation for Balance Sheet
    closing_capital, is_from_capital_account = calculate_closing_capital(profile_id, journal_df)
    
    # --- UPDATED: 3 Tabs (Income, Balance Sheet, Cash Flow) ---
    tab1, tab2, tab3 = st.tabs(["Income Statement", "Balance Sheet", "Cash Flow"])

    with tab1:
        st.subheader("Income Statement (Trading & P&L)")
        # Consolidated View
        income_data = []
        income_data.append(("Sales", total_sales))
        for acc, amt in total_indirect_incomes.items():
            income_data.append((acc, amt))
        
        expense_data = []
        expense_data.append(("Purchases (COGS)", total_purchases))
        for acc, amt in total_indirect_expenses.items():
            expense_data.append((acc, amt))
            
        total_inc = sum([x[1] for x in income_data])
        total_exp = sum([x[1] for x in expense_data])
        
        col1, col2 = st.columns(2)
        with col1:
            st.write("Expenses")
            st.dataframe(pd.DataFrame(expense_data, columns=["Item", "Amount"]), use_container_width=True)
            st.metric("Total Expenses", f"₹{total_exp:,.2f}")
        with col2:
            st.write("Income")
            st.dataframe(pd.DataFrame(income_data, columns=["Item", "Amount"]), use_container_width=True)
            st.metric("Total Income", f"₹{total_inc:,.2f}")
            
        st.markdown("---")
        if net_profit > 0:
            st.success(f"Net Profit: ₹{net_profit:,.2f}")
        else:
            st.error(f"Net Loss: ₹{net_loss:,.2f}")
            
        # Download
        income_df = pd.DataFrame(income_data + [("TOTAL INCOME", total_inc)] + expense_data + [("TOTAL EXPENSE", total_exp)], columns=["Particulars", "Amount"])
        st.download_button("Download Income Statement CSV", income_df.to_csv(index=False).encode('utf-8'), "income_statement.csv", "text/csv")

    with tab2:
        st.subheader("Balance Sheet")
        
        assets_data = []
        liabilities_data = []

        all_accounts_in_journal = journal_df['Account'].unique()
        custom_account_names = [acc['name'] for acc in st.session_state.custom_accounts.get(profile_id, [])]
        all_unique_accounts = sorted(list(set(all_accounts_in_journal) | set(custom_account_names) | set(ACCOUNT_TYPES.keys())))

        for acc in all_unique_accounts:
            # Skip Capital accounts here, as it's added explicitly later
            if acc in ["Capital", "Owner's Investment"]: continue 
            
            acc_type = get_account_type(profile_id, acc)
            balance = get_account_balance(journal_df, acc, profile_id)

            if balance == 0: 
                continue

            if acc_type == 'Asset':
                if balance >= 0: 
                    assets_data.append((acc, f"{balance:,.2f}"))
                elif balance < 0:
                    liabilities_data.append((f"{acc} (Overdrawn)", f"{-balance:,.2f}"))
            
            elif acc_type == 'Liability':
                if balance >= 0:
                    liabilities_data.append((acc, f"{balance:,.2f}"))
                elif balance < 0:
                    assets_data.append((f"{acc} (Advance)", f"{-balance:,.2f}"))
            
        # Add Capital (Rule 2)
        display_hint = f"({is_from_capital_account})" # Fallback indicator
        if closing_capital >= 0:
            liabilities_data.append((f"Capital {display_hint}", f"{closing_capital:,.2f}"))
        else:
            assets_data.append((f"Capital (Deficiency) {display_hint}", f"{-closing_capital:,.2f}"))

        total_liabilities = sum([float(v.replace(',', '').replace('₹','')) for k, v in liabilities_data]) 
        total_assets = sum([float(v.replace(',', '').replace('₹','')) for k, v in assets_data])

        col1, col2 = st.columns(2)
        with col1:
            st.write("Liabilities & Equity")
            liabilities_df = create_account_df(liabilities_data) # Create df with Sr.No.
            st.dataframe(liabilities_df, hide_index=True, use_container_width=True, column_order=("Sr. No.", "Particulars", "Amount (₹)"))
            st.dataframe(create_account_df([("Total", f"{total_liabilities:,.2f}")], is_total=True), hide_index=True, use_container_width=True, column_order=("Sr. No.", "Particulars", "Amount (₹)"))

        with col2:
            st.write("Assets")
            assets_df = create_account_df(assets_data) # Create df with Sr.No.
            st.dataframe(assets_df, hide_index=True, use_container_width=True, column_order=("Sr. No.", "Particulars", "Amount (₹)"))
            st.dataframe(create_account_df([("Total", f"{total_assets:,.2f}")], is_total=True), hide_index=True, use_container_width=True, column_order=("Sr. No.", "Particulars", "Amount (₹)"))

        # Download
        bs_df = pd.DataFrame(liabilities_data + [("Total Liabilities", total_liabilities)] + assets_data + [("Total Assets", total_assets)], columns=["Particulars", "Amount"])
        st.download_button("Download Balance Sheet CSV", bs_df.to_csv(index=False).encode('utf-8'), "balance_sheet.csv", "text/csv")

    with tab3:
        st.subheader("Cash Flow Statement")
        # Simplified Logic
        cash_bank_tx = journal_df[journal_df['Account'].isin(['Cash', 'Bank'])].copy()
        
        def find_contra(row):
            tx_id = row['Transaction ID']
            related_entries = journal_df[journal_df['Transaction ID'] == tx_id]
            if row['Debit'] > 0:
                contra = related_entries[related_entries['Credit'] > 0]['Account'].tolist()
            else:
                contra = related_entries[related_entries['Debit'] > 0]['Account'].tolist()
            
            # --- FIX: Check if contra (list) is not empty (is truthy)
            if contra:
                return contra[0]
            # --- END FIX ---
            return "Unknown"

        cash_bank_tx['Contra'] = cash_bank_tx.apply(find_contra, axis=1)
        
        # Categorization
        op_pattern = 'Sales|Purchase|Debtor|Creditor|Expense|Income|Wages|Rent|Salary'
        inv_pattern = 'Furniture|Machinery|Building|Asset'
        fin_pattern = 'Owner|Capital|Loan'
        
        # Calculate flows
        inflow = cash_bank_tx[cash_bank_tx['Debit'] > 0]
        outflow = cash_bank_tx[cash_bank_tx['Credit'] > 0]
        
        net_op = inflow[inflow['Contra'].str.contains(op_pattern, case=False, regex=True)]['Debit'].sum() - \
                 outflow[outflow['Contra'].str.contains(op_pattern, case=False, regex=True)]['Credit'].sum()
                 
        net_inv = inflow[inflow['Contra'].str.contains(inv_pattern, case=False, regex=True)]['Debit'].sum() - \
                  outflow[outflow['Contra'].str.contains(inv_pattern, case=False, regex=True)]['Credit'].sum()

        net_fin = inflow[inflow['Contra'].str.contains(fin_pattern, case=False, regex=True)]['Debit'].sum() - \
                  outflow[outflow['Contra'].str.contains(fin_pattern, case=False, regex=True)]['Credit'].sum()
        
        st.metric("Operating Cash Flow", f"₹{net_op:,.2f}")
        st.metric("Investing Cash Flow", f"₹{net_inv:,.2f}")
        st.metric("Financing Cash Flow", f"₹{net_fin:,.2f}")
        st.metric("Net Cash Change", f"₹{net_op+net_inv+net_fin:,.2f}")
        
        cf_data = {"Category": ["Operating", "Investing", "Financing", "Net Change"], "Amount": [net_op, net_inv, net_fin, net_op+net_inv+net_fin]}
        st.download_button("Download Cash Flow CSV", pd.DataFrame(cf_data).to_csv(index=False).encode('utf-8'), "cash_flow.csv", "text/csv")


# --- NEW FUNCTION (Extracted from Detailed Reports) ---
def render_past_bills_report(profile_id, journal_df, show_download_button=False):
    """
    Renders a formatted list of all sales/billing transactions.
    Can optionally show a download button.
    """
    # Get all relevant sales-related accounts
    sales_accounts_list = [acc for acc, typ in ACCOUNT_TYPES.items() if typ == 'Income' and acc != 'Discount Received']
    custom_sales_accounts = [acc['name'] for acc in st.session_state.custom_accounts.get(profile_id, []) if acc['type'] == 'Income']
    all_sales_accounts = sales_accounts_list + custom_sales_accounts

    # Find all Transaction IDs that have at least one entry in a sales account or is a purchase entry
    sales_tx_ids = journal_df[journal_df['Account'].isin(all_sales_accounts)]['Transaction ID'].unique()
    purchase_tx_ids = journal_df[journal_df['Account'] == 'Purchases']['Transaction ID'].unique()
    
    # Combine and keep only unique IDs
    all_tx_ids = sorted(list(set(sales_tx_ids) | set(purchase_tx_ids)))

    if len(all_tx_ids) == 0:
        st.info("No billing/sales/purchase transactions found.")
        return # Return early

    report_data = []
    bills_to_render = [] # We will store bill data and status here
    
    # Prepare the list of transactions to render/export
    for tx_id in all_tx_ids:
        tx_df = journal_df[journal_df['Transaction ID'] == tx_id]
        
        # Determine if Sale or Purchase (prioritize Sale info if complex entry)
        is_sale_tx = not tx_df[tx_df['Account'].isin(all_sales_accounts)].empty
        
        if is_sale_tx:
            main_entry = tx_df[tx_df['Account'].isin(all_sales_accounts)].iloc[0]
            transaction_type_label = "Sale"
        else:
            main_entry = tx_df[tx_df['Account'] == 'Purchases'].iloc[0]
            transaction_type_label = "Purchase"

        base_amount = main_entry['Credit'] if is_sale_tx else main_entry['Debit']
        description = main_entry['Description']
        quantity = main_entry['Qty']
        quantity = quantity if pd.notna(quantity) else 1
        rate = base_amount / quantity if quantity > 0 else base_amount
        
        # --- NEW TRACKING METADATA EXTRACTION (Rule 4, 6) ---
        tracking_number = main_entry.get('tracking_number')
        if pd.isna(tracking_number): tracking_number = None
        
        product_received = main_entry.get('product_received', False)
        invoice_sent = main_entry.get('invoice_sent', False)
        invoice_received = main_entry.get('invoice_received', False) # Rule 4
        
        # Use metadata fields for balance/paid if tracked, otherwise calculate on the fly
        # DEFENSIVE CASTING ADDED HERE (Rule 6 fix)
        total_invoice_val_raw = main_entry.get('invoice_total')
        total_paid_raw = main_entry.get('amount_paid')
        remaining_balance_raw = main_entry.get('balance')
        
        total_invoice_val = float(total_invoice_val_raw) if total_invoice_val_raw is not None and pd.notna(total_invoice_val_raw) else calculate_invoice_total(journal_df, tx_id)
        total_paid = float(total_paid_raw) if total_paid_raw is not None and pd.notna(total_paid_raw) else 0.0
        remaining_balance = float(remaining_balance_raw) if remaining_balance_raw is not None and pd.notna(remaining_balance_raw) else 0.0
        
        # If tracking_number is None, reset paid/balance to calculated values for untracked entries
        if tracking_number is None:
             # Ensure calculated values are floats before subtraction (FIX for TypeError)
             calculated_total = calculate_invoice_total(journal_df, tx_id)
             
             # For untracked entries, total_paid is assumed to be the initial cash/bank debit/credit
             # Sale: Cash/Bank Debit amount is total_paid
             initial_cash_tx = tx_df[tx_df['Account'].isin(['Cash', 'Bank'])]
             if is_sale_tx: # Receipt flow
                 initial_paid = initial_cash_tx['Debit'].sum()
             else: # Payment flow
                 initial_paid = initial_cash_tx['Credit'].sum()
             
             total_invoice_val = calculated_total
             total_paid = initial_paid
             remaining_balance = total_invoice_val - total_paid # Error line FIX
        
        # Final cleanup for potential floating point issues
        remaining_balance = max(0.0, remaining_balance) 

        payment_plan_raw = main_entry.get('payment_plan')
        # Rule 2: Load payment plan data if present
        payment_plan = json.loads(payment_plan_raw) if pd.notna(payment_plan_raw) and payment_plan_raw else None
        
        # --- END NEW TRACKING METADATA EXTRACTION ---

        # Get other details
        date = tx_df['Date'].iloc[0].strftime('%Y-%m-%d')
        narration = tx_df['Narration'].iloc[0]
        
        # Status Determination (Rule 4)
        if total_invoice_val == 0:
             status = "N/A"
        elif remaining_balance <= 0.01: # float tolerance
            status = "PAID"
        elif total_paid > 0:
            status = f"PARTIALLY PAID (₹{remaining_balance:,.2f})"
        else:
            status = "UNPAID"

        # This data is for the CSV (Rule 4)
        report_data.append({
            "Date": date,
            "Type": transaction_type_label, 
            "Description": description,
            "Tracking No": tracking_number,
            "Total Amount": total_invoice_val,
            "Paid Amount": total_paid, 
            "Balance Remaining": remaining_balance, 
            "Product Received": "Yes" if product_received else "No", 
            "Invoice Received": "Yes" if invoice_received else "No", # Rule 4
            "Invoice Sent": "Yes" if invoice_sent else "No", 
            "Status": status, # Rule 4
            "Quantity": quantity,
            "Rate": rate,
            "Narration": narration,
            "Payment Plan": payment_plan_raw # Rule 5: Include plan data
        })
        
        # This data is for the interactive UI
        bills_to_render.append({
            "tx_id": tx_id,
            "date": date,
            "description": description,
            "total_amount": total_invoice_val,
            "paid_amount": total_paid,
            "remaining_balance": remaining_balance,
            "tracking_number": tracking_number,
            "payment_plan": payment_plan, # Pass parsed plan
            "status": status,
            "product_received": product_received, 
            "invoice_sent": invoice_sent,
            "invoice_received": invoice_received, # Rule 4
            "is_sale": is_sale_tx
        })

    # Rule 4: Sort list: Invoices Received (purchase) first, then newest date first
    # Sorting key: (Invoice Received, Date) descending
    bills_to_render.sort(key=lambda x: (x['invoice_received'], x['date']), reverse=True)


    # --- Render the Interactive List ---
    st.markdown("""
    <style>
        .bill-row {
            border-bottom: 1px solid #444; 
            padding-top: 10px; 
            padding-bottom: 10px;
        }
        .sale-badge { background-color: #d1e7dd; color: #0f5132; padding: 2px 5px; border-radius: 4px; font-weight: bold; }
        .purchase-badge { background-color: #f8d7da; color: #842029; padding: 2px 5px; border-radius: 4px; font-weight: bold; }
    </style>
    """, unsafe_allow_html=True)

    for i, bill in enumerate(bills_to_render):
        st.markdown(f"<div class='bill-row'>", unsafe_allow_html=True) # Start row container
        col1, col2 = st.columns([3, 1]) # 75% width for info, 25% for status/action
        
        with col1:
            type_badge = "<span class='sale-badge'>SALE (Inv Sent)</span>" if bill['is_sale'] else "<span class='purchase-badge'>PURCHASE (Inv Rcvd)</span>"
            st.markdown(f"**{bill['date']}** | {type_badge} | **TOTAL: ₹{bill['total_amount']:,.2f}**")
            st.caption(f"Details: {bill['description']}")
            
            # --- MODIFIED: Show Paid and Balance with Tracking Number and new flags (Rule 4) ---
            track_info = f"Tracking #: **{bill['tracking_number']}**" if bill['tracking_number'] else "Ref: N/A (Untracked)"
            prod_status_label = "Received" if bill['invoice_received'] else "Delivered"
            prod_status = f"✔️ {prod_status_label}" if bill['product_received'] else f"❌ Pending {prod_status_label}"
            
            # Show Invoice Sent status only for Sales, Invoice Received for Purchases (visual cleanup)
            inv_status_label = "Inv. Received" if bill['invoice_received'] else "Inv. Sent"
            inv_status_check = bill['invoice_received'] or bill['invoice_sent'] # Check relevant flag
            inv_status = f"✔️ {inv_status_label}" if inv_status_check else f"❌ Pending {inv_status_label}"
            
            # Rule 5: Show EMI Summary
            emi_text = ""
            if bill['payment_plan'] and bill['payment_plan'].get('type') == 'EMI':
                 paid_inst = bill['payment_plan'].get('paid_installments', 0)
                 total_inst = bill['payment_plan'].get('installments', 0)
                 emi_text = f" | **EMI: {paid_inst}/{total_inst}**"
            
            st.markdown(f"<small>{track_info}{emi_text} | **Paid: ₹{bill['paid_amount']:,.2f}** | **Bal: ₹{bill['remaining_balance']:,.2f}**</small>", unsafe_allow_html=True)
            if bill['tracking_number']:
                 st.markdown(f"<small>{prod_status} | {inv_status}</small>", unsafe_allow_html=True) # NEW STATUS LINE
            # --- END MODIFICATION ---
            
        with col2:
            if bill['status'] == "PAID" or bill['remaining_balance'] < 0.01:
                 st.success(f"✔️ PAID")
            else:
                st.error(f"Status: {bill['status']}")
                
                # Payment method should be "Cash" or "Bank" when paying remaining balance
                payment_options = ["Cash", "Bank"]
                
                # Find the opposing account (Debtors for Sale, Creditors for Purchase)
                if bill['is_sale']:
                     settle_verb = "Receive"
                     settle_acct = "Debtors (Receivables)"
                else:
                     settle_verb = "Pay"
                     settle_acct = "Creditors (Payables)"
                
                # --- MODIFIED: Logic for EMI vs Normal Payment ---
                if bill['payment_plan'] and bill['payment_plan'].get('type') == 'EMI': # Rule 3 logic
                    st.info(f"EMI: {bill['payment_plan']['paid_installments']}/{bill['payment_plan']['installments']}")
                    
                    schedule = bill['payment_plan']['schedule']
                    next_installment_index = bill['payment_plan']['paid_installments']
                    
                    if next_installment_index < len(schedule):
                        next_inst = schedule[next_installment_index]
                        next_amount = next_inst['amount']
                        next_date = next_inst['due_date']
                        
                        st.write(f"Next Due ({next_date}): ₹{next_amount:,.2f}")
                        
                        if st.button(f"{settle_verb} Inst. (₹{next_amount:.0f})", key=f"pay_emi_{bill['tx_id']}_{next_installment_index}"):
                             # Rule 3: Mark installment paid and trigger payment journal entry
                            mark_bill_paid_callback(bill['tx_id'], "Bank", amount_to_pay=next_amount, is_installment=True, schedule_index=next_installment_index)
                            st.rerun()
                    else:
                        st.success("All installments paid!")
                else:
                    payment_method = st.selectbox(f"{settle_verb} via:", payment_options, key=f"pay_method_{bill['tx_id']}")
                    
                    # Partial Payment Option
                    pay_amt_input = st.number_input("Amount", value=float(bill['remaining_balance']), max_value=float(bill['remaining_balance']), key=f"amt_{bill['tx_id']}")
                    
                    if st.button(f"Record {settle_verb}", key=f"pay_{bill['tx_id']}"):
                         mark_bill_paid_callback(bill['tx_id'], payment_method, amount_to_pay=pay_amt_input)
                         st.rerun()
                # --- END MODIFICATION ---
        
        st.markdown(f"</div>", unsafe_allow_html=True) # End row container
        
    # --- Add the download button for the new DataFrame ---
    if show_download_button and report_data:
        st.markdown("---")
        st.subheader("Export Billing Report")
        
        billing_report_df = pd.DataFrame(report_data)
        # Re-order columns for the CSV (Rule 4)
        column_order = [
            "Date", "Type", "Description", "Tracking No", "Payment Plan", "Product Received", "Invoice Received", "Invoice Sent",
            "Total Amount", "Paid Amount", "Balance Remaining", "Status", 
            "Quantity", "Rate", "Narration"
        ]
        # Filter df to only columns that exist
        final_columns = [col for col in column_order if col in billing_report_df.columns]
        billing_report_df = billing_report_df[final_columns]
        
        csv = billing_report_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Download Billing Report as CSV",
            data=csv,
            file_name=f'billing_report_summary_{profile_id}.csv',
            mime='text/csv'
        )
# --- END OF MODIFIED FUNCTION ---

def render_detailed_reports():
    st.title("📚 Detailed Reports")
    profile_id = st.session_state.logged_in_profile_id 
    journal_df = st.session_state.journals.get(profile_id, pd.DataFrame())

    if journal_df.empty:
        st.warning("No transactions to generate reports.")
        return

    def find_contra_account(row):
        tx_id = row['Transaction ID']
        related_entries = journal_df[journal_df['Transaction ID'] == tx_id]
        if row['Debit'] > 0:
            contra = related_entries[related_entries['Credit'] > 0]['Account'].tolist()
        else:
            contra = related_entries[related_entries['Debit'] > 0]['Account'].tolist()
        contra = [acc for acc in contra if acc != row['Account']]
        return ', '.join(contra) if contra else 'N/A'

    all_accounts_in_journal = journal_df['Account'].unique()
    custom_account_names = [acc['name'] for acc in st.session_state.custom_accounts.get(profile_id, [])]
    all_unique_accounts = sorted(list(set(all_accounts_in_journal) | set(custom_account_names) | set(ACCOUNT_TYPES.keys())))
    
    report_type = st.selectbox("Select Report Type", [
        "Day Book", "Cash Book", "Ledger Account", "Trial Balance",
        "Outstanding Summary", "Cash Flow Statement (Simplified)", "Ratio Analysis",
        "Billing Report" 
    ])

    if report_type == "Day Book":
        st.subheader("Day Book (All Entries)")
        day_book_df = journal_df.sort_values(by="Date").reset_index(drop=True) # Reset index before adding Sr.No.
        day_book_df.insert(0, "Sr. No.", range(1, 1 + len(day_book_df))) # Add Sr. No.
        display_df = day_book_df[["Sr. No.", "Date", "Account", "Debit", "Credit", "Narration"]].copy()
        display_df['Date'] = display_df['Date'].dt.strftime('%Y-%m-%d')
        st.dataframe(display_df, hide_index=True, use_container_width=True)

    elif report_type == "Cash Book":
        st.subheader("Cash Book (Cash & Bank Accounts)")
        cash_bank_df = journal_df[journal_df['Account'].isin(['Cash', 'Bank'])].sort_values(by="Date").reset_index(drop=True)
        cash_bank_df['Contra Account'] = cash_bank_df.apply(find_contra_account, axis=1)
        cash_bank_df.insert(0, "Sr. No.", range(1, 1 + len(cash_bank_df))) # Add Sr. No.
        display_df = cash_bank_df[["Sr. No.", "Date", "Account", "Contra Account", "Debit", "Credit", "Narration"]].copy()
        display_df['Date'] = display_df['Date'].dt.strftime('%Y-%m-%d')
        st.dataframe(display_df, hide_index=True, use_container_width=True)
        cash_balance = get_account_balance(journal_df, "Cash", profile_id)
        bank_balance = get_account_balance(journal_df, "Bank", profile_id)
        st.metric("Closing Cash Balance", f"₹{cash_balance:,.2f}")
        st.metric("Closing Bank Balance", f"₹{bank_balance:,.2f}")

    elif report_type == "Ledger Account":
        st.subheader("Ledger Account View")
        selected_account = st.selectbox("Select Account", all_unique_accounts)
        if selected_account:
            ledger_df = journal_df[journal_df['Account'] == selected_account].sort_values(by="Date").reset_index(drop=True)
            ledger_df['Contra Account'] = ledger_df.apply(find_contra_account, axis=1)
            balance = 0
            running_balances = []
            acc_type = get_account_type(profile_id, selected_account)
            for _, row in ledger_df.iterrows():
                if acc_type in ['Asset', 'Expense']: balance += row['Debit'] - row['Credit']
                else: balance += row['Credit'] - row['Debit']
                running_balances.append(f"{balance:,.2f}")
            ledger_df['Balance'] = running_balances
            ledger_df.insert(0, "Sr. No.", range(1, 1 + len(ledger_df))) # Add Sr. No.
            display_df = ledger_df[["Sr. No.", "Date", "Contra Account", "Debit", "Credit", "Balance", "Narration"]].copy()
            display_df['Date'] = display_df['Date'].dt.strftime('%Y-%m-%d')
            st.dataframe(display_df, hide_index=True, use_container_width=True)
            closing_balance = get_account_balance(journal_df, selected_account, profile_id)
            balance_type = "Dr" if acc_type in ['Asset', 'Expense'] and closing_balance >= 0 else \
                           "Cr" if acc_type in ['Liability', 'Income', 'Capital'] and closing_balance >= 0 else \
                           "Cr (Negative)" if acc_type in ['Asset', 'Expense'] and closing_balance < 0 else \
                           "Dr (Negative)"
            st.metric(f"Closing Balance ({balance_type})", f"₹{abs(closing_balance):,.2f}")

    elif report_type == "Trial Balance":
        st.subheader("Trial Balance")
        trial_balance_data = []
        total_debit = 0
        total_credit = 0
        for acc in all_unique_accounts:
            balance = get_account_balance(journal_df, acc, profile_id)
            acc_type = get_account_type(profile_id, acc)
            
            debit_bal = 0
            credit_bal = 0
            if acc_type in ['Asset', 'Expense']:
                if balance > 0: debit_bal = balance
                else: credit_bal = -balance 
            else: 
                if balance > 0: credit_bal = balance
                else: debit_bal = -balance 

            if debit_bal != 0 or credit_bal != 0:
                trial_balance_data.append([acc, f"{debit_bal:,.2f}", f"{credit_bal:,.2f}"])
                total_debit += debit_bal
                total_credit += credit_bal
        
        trial_balance_df = pd.DataFrame(trial_balance_data, columns=["Account", "Debit Balance (₹)", "Credit Balance (₹)"])
        trial_balance_df.insert(0, "Sr. No.", range(1, 1 + len(trial_balance_df))) # Add Sr. No.
        st.dataframe(trial_balance_df, hide_index=True, use_container_width=True)
        
        st.markdown("---")
        col1, col2 = st.columns(2)
        col1.metric("Total Debits", f"₹{total_debit:,.2f}")
        col2.metric("Total Credits", f"₹{total_credit:,.2f}")
        if abs(total_debit - total_credit) > 0.01: 
            st.error("Trial Balance does not match!")

    # --- MODIFIED BLOCK ---
    elif report_type == "Billing Report":
        st.subheader("Billing Report (Sales/Purchase Register)")
        # Call the new reusable function, and show the download button
        render_past_bills_report(profile_id, journal_df, show_download_button=True)
    # --- END OF MODIFIED BLOCK ---

    elif report_type == "Outstanding Summary":
        st.subheader("Outstanding Summary")
        receivables = get_account_balance(journal_df, "Debtors (Receivables)", profile_id)
        payables = get_account_balance(journal_df, "Creditors (Payables)", profile_id)
        
        col1, col2 = st.columns(2)
        col1.metric("Total Receivables (Debtors)", f"₹{receivables:,.2f}")
        col2.metric("Total Payables (Creditors)", f"₹{payables:,.2f}")
        
        st.info("Note: Detailed breakdown by party requires adding individual debtor/creditor accounts.")

    elif report_type == "Cash Flow Statement (Simplified)":
        st.subheader("Cash Flow Statement (Simplified)")
        
        cash_bank_tx = journal_df[journal_df['Account'].isin(['Cash', 'Bank'])].copy()
        cash_bank_tx['Contra Account'] = cash_bank_tx.apply(find_contra_account, axis=1)

        op_in_pattern = 'Sales|Debtors|Revenue|Commission|Interest Received|Rent Received|Discount Received'
        op_out_pattern = 'Purchase|Creditors|Wages|Rent Paid|Salaries|Printing|Advertising|Telephone|Repairs'
        inv_out_pattern = 'Furniture|Machinery|Building'
        
        operating_inflow = cash_bank_tx[(cash_bank_tx['Debit'] > 0) & (cash_bank_tx['Contra Account'].str.contains(op_in_pattern, case=False, na=False, regex=True))]['Debit'].sum()
        operating_outflow = cash_bank_tx[(cash_bank_tx['Credit'] > 0) & (cash_bank_tx['Contra Account'].str.contains(op_out_pattern, case=False, na=False, regex=True))]['Credit'].sum()
        
        investing_outflow = cash_bank_tx[(cash_bank_tx['Credit'] > 0) & (cash_bank_tx['Contra Account'].str.contains(inv_out_pattern, case=False, na=False, regex=True))]['Credit'].sum()
        
        financing_inflow = cash_bank_tx[(cash_bank_tx['Debit'] > 0) & (cash_bank_tx['Contra Account'] == "Owner's Investment")]['Debit'].sum()
        
        net_operating = operating_inflow - operating_outflow
        net_investing = -investing_outflow 
        net_financing = financing_inflow   

        net_cash_flow = net_operating + net_investing + net_financing
        
        st.metric("Operating Cash Flow", f"₹{net_operating:,.2f}")
        st.metric("Investing Cash Flow", f"₹{net_inv:,.2f}")
        st.metric("Financing Cash Flow", f"₹{net_fin:,.2f}")
        st.markdown("---")
        st.metric("Net Increase/(Decrease) in Cash & Cash Equivalents", f"₹{net_cash_flow:,.2f}")
        st.info("Note: This is a simplified categorization. Add specific accounts or rules for more accuracy.")

    elif report_type == "Ratio Analysis":
        st.subheader("Ratio Analysis (Basic)")

        total_sales = journal_df[journal_df['Account'] == 'Sales']['Credit'].sum()
        total_purchases = journal_df[journal_df['Account'] == 'Purchases']['Debit'].sum()
        gross_profit = max(0, total_sales - total_purchases)
        total_income = journal_df[journal_df['Type'] == 'Income']['Credit'].sum()
        total_expense = journal_df[journal_df['Type'] == 'Expense']['Debit'].sum()
        net_profit = total_income - total_expense

        ratios = {}
        if total_sales > 0:
            ratios["Gross Profit Ratio"] = f"{(gross_profit / total_sales * 100):.2f}%"
            ratios["Net Profit Ratio"] = f"{(net_profit / total_sales * 100):.2f}%"
        else:
             ratios["Gross Profit Ratio"] = "N/A (No Sales)"
             ratios["Net Profit Ratio"] = "N/A (No Sales)"
        
        current_assets = sum(get_account_balance(journal_df, acc, profile_id) for acc in ["Cash", "Bank", "Debtors (Receivables)", "Input SGST", "Input CGST"] if get_account_balance(journal_df, acc, profile_id) > 0)
        current_liabilities = sum(get_account_balance(journal_df, acc, profile_id) for acc in ["Creditors (Payables)", "SGST Payable", "CGST Payable"] if get_account_balance(journal_df, acc, profile_id) > 0)
        
        current_liabilities += sum(-get_account_balance(journal_df, acc, profile_id) for acc in ["Cash", "Bank"] if get_account_balance(journal_df, acc, profile_id) < 0)
        
        current_assets += sum(-get_account_balance(journal_df, acc, profile_id) for acc in ["Creditors (Payables)"] if get_account_balance(journal_df, acc, profile_id) < 0)

        if current_liabilities > 0:
            ratios["Current Ratio"] = f"{current_assets / current_liabilities:.2f}"
        else:
             ratios["Current Ratio"] = "N/A (No Current Liabilities)"
        
        for name, value in ratios.items():
            st.metric(name, value)
        
        st.info("Note: Current Ratio is simplified based on available accounts.")

def deduce_entry_from_description(description):
    """
    Analyzes a transaction description string to deduce the accounts and payment mode.
    Returns a dictionary with 'account' and 'payment_mode'.
    """
    desc_lower = description.lower()
    
    primary_account = "Purchases" 
    payment_mode = "Cash" 
    
    if "started business" in desc_lower and "with cash" in desc_lower:
        return {"account": "Owner's Investment", "payment_mode": "Cash"}
    if "furniture" in desc_lower:
        primary_account = "Furniture"
    elif "rent" in desc_lower:
        primary_account = "Rent Paid"
    elif "goods" in desc_lower or "purchased" in desc_lower:
        primary_account = "Purchases"
    elif "paid" in desc_lower and "to" in desc_lower:
        primary_account = "Creditors (Payables)" 
        
        match = re.search(r'paid\s+.*?\s+to\s+([a-zA-Z]+)', desc_lower)
        if match:
             
             pass 

    if "for cash" in desc_lower:
        payment_mode = "Cash"
    
    elif re.search(r'(goods|purchased)\s+.*?from\s+[a-zA-Z]+', desc_lower) and "for cash" not in desc_lower:
        payment_mode = "On Credit (Payable)"
        
    return {"account": primary_account, "payment_mode": payment_mode}

def parse_multiple_transactions(text):
    """
    Parses OCR text containing multiple line-item transactions.
    """
    lines = text.strip().split('\n')
    transactions = []
    current_year = str(datetime.now().year) 
    current_date_str = ""

    year_match = re.search(r'\b(20\d{2})\b', text)
    if year_match:
        current_year = year_match.group(1)

    amount_regex = re.compile(r'([\d,]+\.?\d*)\s*$')
    
    date_regex = re.compile(r'^([a-zA-Z]+\.?\s+\d{1,2})\s+')
    
    day_only_regex = re.compile(r'^(\d{1,2})\s+')

    for line in lines:
        line = line.strip()
        if not line:
            continue

        description = line 
        
        date_match = date_regex.match(line)
        if date_match:
            current_date_str = date_match.group(1).replace('.', '') 
            description = date_regex.sub('', line).strip()
        else:
            
            day_match = day_only_regex.match(line)
            if day_match and current_date_str:
                month = current_date_str.split()[0]
                current_date_str = f"{month} {day_match.group(1)}"
                description = day_only_regex.sub('', line).strip()
            
            elif not current_date_str: 
                 continue 
            
        amount_match = amount_regex.search(description)
        if amount_match:
            amount_str = amount_match.group(1).replace(',', '')
            try:
                amount = float(amount_str)
            except ValueError:
                continue 
            
            description = amount_regex.sub('', description).strip()
        else:
            continue 

        if current_date_str:
            try:
                
                full_date_str = f"{current_date_str} {current_year}"
                
                try:
                    date_obj = datetime.strptime(full_date_str, '%B %d %Y')
                except ValueError:
                     date_obj = datetime.strptime(full_date_str, '%b %d %Y')

                
                deduced = deduce_entry_from_description(description)

                transactions.append({
                    "Date": date_obj,
                    "Particulars": description,
                    "Amount": amount,
                    "Primary Account": deduced["account"],
                    "Payment Mode": deduced["payment_mode"]
                })
            except ValueError as e:
                
                print(f"Date parsing error for '{full_date_str}': {e}") 
                continue
                
    return transactions

def render_scan_document():
    
    st.title("📸 Scan Document & Auto-Entry")
    st.info("Upload an image with multiple transactions. The app will analyze them for you to review and record.")
    
    profile_id = st.session_state.logged_in_profile_id 
    uploaded_file = st.file_uploader("Upload an image to create transactions", type=['png', 'jpg', 'jpeg'], key="file_uploader")

    # Add debugging message about Tesseract status
    if not tesseract_found:
        st.error("Tesseract OCR is not detected or configured correctly. Image scanning will not work.")
        return # Stop further processing if Tesseract isn't available

    if uploaded_file is not None:
        current_file_key = (uploaded_file.name, uploaded_file.size)
        # Check if this specific file instance has already been processed in this session run
        if current_file_key != st.session_state.get('processed_file_key'):
            st.session_state.processed_file_key = current_file_key # Mark as processed immediately
            st.session_state.guessed_transactions = [] # Clear previous guesses
            extracted_text = "" # Initialize extracted_text

            try:
                image = Image.open(uploaded_file)
                st.image(image, caption='Uploaded Image', use_column_width=True)
                
                with st.spinner("Analyzing document..."):
                    extracted_text = process_image_and_extract_text(image) # Call the function
                    
                    # --- Debugging ---
                    st.write("--- Debug Info ---")
                    if extracted_text and extracted_text.strip():
                        st.text("Raw Extracted Text:")
                        st.code(extracted_text)
                        # Now parse the extracted text
                        st.session_state.guessed_transactions = parse_multiple_transactions(extracted_text)
                        st.text("Parsed Transactions:")
                        st.write(st.session_state.guessed_transactions)
                    else:
                        st.error("Could not extract any meaningful text from the image.")
                    st.write("--- End Debug Info ---")
                
                if not st.session_state.guessed_transactions and extracted_text and extracted_text.strip():
                     st.warning("Extracted text, but could not identify any complete transactions. Please check image format/quality.")
                elif not st.session_state.guessed_transactions:
                     pass # Error already shown if text extraction failed

                # We need rerun ONLY if parsing was successful to show the editor
                if st.session_state.guessed_transactions:
                    st.rerun() # Rerun to display the editor form below

            except Exception as e:
                st.error(f"An error occurred during image processing: {e}")
                st.session_state.guessed_transactions = []
                # Also display raw text if extraction happened before error
                if extracted_text:
                     with st.expander("View Raw Extracted Text (before error)"):
                          st.code(extracted_text)

    # Display the editor form only if transactions were successfully guessed AND we are in the rerun state
    # Use len check instead of just truthiness check for clarity
    if 'guessed_transactions' in st.session_state and len(st.session_state.guessed_transactions) > 0:
        st.subheader("Review Deduced Transactions")
        st.info("Please review the transactions identified from the document. You can make corrections before recording.")
        
        df_to_edit = pd.DataFrame(st.session_state.guessed_transactions)
        
        with st.form("review_transactions_form"):
            edited_df = st.data_editor(
                df_to_edit,
                column_config={
                    "Date": st.column_config.DateColumn("Date", format="YYYY-MM-DD"),
                    "Particulars": st.column_config.TextColumn("Particulars (Description from Image)", width="large"),
                    "Amount": st.column_config.NumberColumn("Amount (₹)", format="%.2f"),
                },
                column_order=("Date", "Particulars", "Primary Account", "Payment Mode", "Amount"),
                num_rows="dynamic",
                use_container_width=True
            )
            
            submitted = st.form_submit_button("Record All Transactions")
            if submitted:
                with st.spinner("Recording transactions..."):
                    recorded_count = 0
                    skipped_count = 0
                    for tx in edited_df.to_dict('records'):
                        
                        narration_text = tx.get('Particulars', '') 
                        # Basic check if essential data is present
                        if tx.get('Date') and tx.get('Primary Account') and tx.get('Amount') and tx.get('Payment Mode'):
                            add_transaction(
                                profile_id=profile_id,
                                date=tx['Date'],
                                account=tx['Primary Account'],
                                base_amount=tx['Amount'],
                                qty=1, sgst_rate=0.0, cgst_rate=0.0,
                                description=narration_text, 
                                narration=narration_text,   
                                payment_mode=tx['Payment Mode'],
                                discount_amount=0.0
                            )
                            recorded_count += 1
                        else:
                            skipped_count += 1
                            st.warning(f"Skipping row due to missing data: {tx}")

                if skipped_count > 0:
                     st.session_state.transaction_message = f"{recorded_count} transactions recorded successfully. {skipped_count} rows skipped due to missing data."
                else:
                     st.session_state.transaction_message = f"{recorded_count} transactions recorded successfully!"

                st.session_state.guessed_transactions = [] 
                st.session_state.processed_file_key = None 
                st.rerun()

def get_account_type(profile_id, account_name):
    
    if account_name in ACCOUNT_TYPES:
        return ACCOUNT_TYPES[account_name]
    
    custom_accounts = st.session_state.custom_accounts.get(profile_id, [])
    for acc in custom_accounts:
        if acc['name'] == account_name:
            return acc['type']
    
    # Rule 1: Ensure any row referring to "Capital" gets the Capital type
    if account_name == "Capital":
        return "Capital"
    
    return "Unknown" 

# --- Replaced function: process_image_and_extract_text ---
def process_image_and_extract_text(image):
    # Uses OpenCV and Tesseract to extract text from a PIL image.
    img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
    thresh = cv2.adaptiveThreshold(img_cv, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    # Add config for better table parsing if needed, e.g., --psm 6
    return pytesseract.image_to_string(thresh, config='--psm 6')

# --- Replaced function: parse_text_for_details ---
# This function is less relevant now with parse_multiple_transactions, kept for legacy/potential use
def parse_text_for_details(text):
    # Parses extracted text for date and amount using regular expressions.
    parsed_data = {}
    date_pattern = r'(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b[a-z]* \d{1,2},? \d{4})'
    date_match = re.search(date_pattern, text, re.IGNORECASE)
    if date_match:
        try: parsed_data['date'] = pd.to_datetime(date_match.group(0), errors='coerce').date()
        except Exception: pass

    # Improved pattern to find the highest amount, likely the total
    amount_pattern = r'[\s₹$]*([\d,]+\.?\d*)\b' # Allow optional currency, handle comma
    amount_matches = re.findall(amount_pattern, text, re.IGNORECASE)
    if amount_matches:
        amounts = []
        for a in amount_matches:
            try:
                 amounts.append(float(a.replace(',', '')))
            except ValueError:
                 continue
        parsed_data['amount'] = max(amounts) if amounts else 0.01

    return parsed_data

# --- Replaced function: add_transaction (Rule 1, 6) ---
def add_transaction(profile_id, date, account, base_amount, qty, sgst_rate, cgst_rate, description, narration, payment_mode, discount_amount=0.0, transaction_id=None, tracking_number=None, payment_plan=None, advance_amount=0.0, party_name=None, advance_amount_used=0.0, customer_name_adv=None, product_received=False, amount_paid=0.0, balance_remaining=0.0, invoice_sent=False, invoice_type=None, invoice_received=False, invoice_total=0.0, balance=0.0): # Rule 6: Added new tracking metadata fields
    # Adds or updates a transaction in the profile-specific journal.
    ALL_COLUMNS = ["Date", "Account", "Description", "Type", "Debit", "Credit", "Qty", 
                   "Transaction ID", "Narration", "tracking_number", "payment_plan", 
                   "advance_amount", "party_name", "type", "customer", "used_advance", 
                   "advance_reference", "master_tracking", "credit_type", 
                   "product_received", "amount_paid", "balance_remaining", "invoice_sent", 
                   "invoice_type", "invoice_received", "invoice_total", "balance"] # Used for robust creation
                   
    journal_df = st.session_state.journals.get(profile_id, pd.DataFrame(columns=ALL_COLUMNS))
    account_type = get_account_type(profile_id, account)

    # Auto-detect account type if unknown based on context (moved from main add_transaction body)
    if account_type == "Unknown":
         if payment_mode == "On Credit (Payable)" or payment_mode == "Vendor Credit": # Added Vendor Credit
             account_type = "Liability"
             if account not in ACCOUNT_TYPES:
                  ACCOUNT_TYPES[account] = "Liability"
                  # st.info(f"Auto-detected '{account}' as Creditor.") # Reduce verbosity
         elif payment_mode == "On Credit (Receivable)":
              account_type = "Asset"
              if account not in ACCOUNT_TYPES:
                  ACCOUNT_TYPES[account] = "Asset"
                  # st.info(f"Auto-detected '{account}' as Debtor.")
         elif "paid" in str(narration).lower(): # Simple check if it's likely an expense
              account_type = "Expense"
              if account not in ACCOUNT_TYPES:
                   ACCOUNT_TYPES[account] = "Expense"
                   # st.info(f"Auto-detected '{account}' as Expense.")
         # Rule 1: Ensure Capital posts correctly if auto-detected
         elif account == "Capital":
              account_type = "Capital"
         # Add more rules here if needed

    tx_id = transaction_id or str(uuid.uuid4())
    
    # --- MODIFIED: Updated logic for Credit vs Cash (Rule 1) ---
    CREDIT_MODES = [
        "On Credit (Receivable)", "On Credit (Payable)", 
        "Vendor Credit", "Customer Credit", 
        "Credit Note Adjustment", "EMI (Installments)", 
        "Advance Money Received", "Customer Advance Received", # Advance/Liability types
        "Contra Transfer From Other Bank", "Capital" # ADDED: Capital payment mode
    ]
    is_credit_mode = payment_mode in CREDIT_MODES
    
    # Determine the actual cash/bank offset account (used when payment is NOT credit)
    offset_account = "Cash" # Default
    if payment_mode in ["Bank Transfer / NEFT / RTGS", "Check", "UPI", "Card Payment", "Wallet (PayTM, Amazon Pay)", "Bank", "Cheque", "Online Transfer", 
                        "UPI (Google Pay / PhonePe / PayTM)", "Cheque Received", "Card Swipe (POS)", "Online Payment Gateway (Razorpay, PayU, etc.)", 
                        "IMPS", "Demand Draft (DD)", "Wallet Payment (PayTM Wallet, Amazon Pay Wallet)"]: 
        offset_account = "Bank"
    elif payment_mode == "Petty Cash": offset_account = "Petty Cash"
    
    offset_account_type = ACCOUNT_TYPES.get(offset_account, "Unknown")
    
    taxable_amount = base_amount - discount_amount
    if taxable_amount < 0:
        st.error(f"Discount ({discount_amount}) cannot be greater than the base amount ({base_amount}) for transaction: {narration}")
        return

    sgst_amount = taxable_amount * (sgst_rate / 100)
    cgst_amount = taxable_amount * (cgst_rate / 100)
    total_amount = taxable_amount + sgst_amount + cgst_amount
    
    if description is None:
        description = "" 

    # Merge advance_amount and advance_amount_used. The arg passed is context dependent.
    final_advance_meta = advance_amount if advance_amount > 0 else advance_amount_used

    # --- Save Advanced Specific Metadata ---
    adv_type_meta = "advance" if payment_mode == "Advance Money Received" else None
    adv_cust_meta = customer_name_adv if payment_mode == "Advance Money Received" else party_name # Store customer
    used_adv_val = advance_amount_used if advance_amount_used > 0 else None
    credit_type_flag = True if is_credit_mode else False
    
    # --- Combined Tracking Metadata (Rule 6) ---
    tracking_data = {
        'tracking_number': tracking_number, 'payment_plan': payment_plan, 'advance_amount': final_advance_meta, 'party_name': party_name,
        'type': adv_type_meta, 'customer': adv_cust_meta, 'used_advance': used_adv_val, 'master_tracking': None, 'credit_type': credit_type_flag,
        'product_received': product_received, 'amount_paid': amount_paid, 'balance_remaining': balance_remaining, 'invoice_sent': invoice_sent,
        'invoice_type': invoice_type, 'invoice_received': invoice_received, 'invoice_total': invoice_total, 'balance': balance # Rule 6
    }
    
    common_data = {'Date': pd.to_datetime(date), 'Transaction ID': tx_id, 'Narration': narration, 'Description': description, **tracking_data}
    new_entries = []

    # --- CAPITAL INVESTMENT/WITHDRAWAL LOGIC ---
    if payment_mode == "Capital":
        # ... (Capital logic remains unchanged, ensures correct journaling)
        if account_type in ['Expense', 'Asset']:
            # Withdrawal (Payment/Expense form): Expense/Asset DR, Capital CR (Funds from owner's capital)
            new_entries.append({'Account': account, 'Type': account_type, 'Debit': base_amount, 'Credit': 0, 'Qty': qty if qty > 1 else None, **common_data})
            if sgst_amount > 0: new_entries.append({'Account': 'Input SGST', 'Type': 'Asset', 'Debit': sgst_amount, 'Credit': 0, **common_data})
            if cgst_amount > 0: new_entries.append({'Account': 'Input CGST', 'Type': 'Asset', 'Debit': cgst_amount, 'Credit': 0, **common_data})
            
            new_entries.append({'Account': 'Capital', 'Type': 'Capital', 'Debit': 0, 'Credit': total_amount, **common_data})

            if discount_amount > 0: 
                 new_entries.append({'Account': 'Discount Received', 'Type': 'Income', 'Debit': 0, 'Credit': discount_amount, **common_data})

        elif account_type in ['Income', 'Liability', 'Capital']:
            # Investment (Receipt/Income form): Cash/Bank DR, Capital CR (Funds going into business)
            cash_account = "Cash" if account == "Cash" else "Bank" # Default offset to Bank if main account isn't cash
            
            new_entries.append({'Account': cash_account, 'Type': 'Asset', 'Debit': total_amount, 'Credit': 0, **common_data})
            new_entries.append({'Account': 'Capital', 'Type': 'Capital', 'Debit': 0, 'Credit': total_amount, **common_data})
            
        # Stop processing standard entries
        new_df = pd.DataFrame(new_entries)
        for col in journal_df.columns:
            if col not in new_df.columns: new_df[col] = None 
        new_df = new_df[journal_df.columns] 
        st.session_state.journals[profile_id] = pd.concat([journal_df, new_df], ignore_index=True)
        if tracking_number: update_tracking_sequence_from_string(tracking_number)
        save_journals()
        return # Early exit for this special case
    # --- END CAPITAL INVESTMENT/WITHDRAWAL LOGIC ---
    
    # Note: If the main account is exactly "Owner's Investment" (legacy), treat as investment.
    if account == "Owner's Investment": # Handle legacy account name
        # Rule 1: Ensure explicit Capital posting
        new_entries.append({'Account': 'Cash', 'Type': 'Asset', 'Debit': base_amount, 'Credit': 0, **common_data})
        new_entries.append({'Account': "Capital", 'Type': 'Capital', 'Debit': 0, 'Credit': base_amount, **common_data}) 

    
    elif account == "Creditors (Payables)" and payment_mode != "On Credit (Payable)" and payment_mode != "Vendor Credit": 
         # Payment AGAINST Creditors (Direct Payment)
         new_entries.append({'Account': account, 'Type': 'Liability', 'Debit': base_amount, 'Credit': 0, **common_data})
         new_entries.append({'Account': offset_account, 'Type': offset_account_type, 'Debit': 0, 'Credit': total_amount, **common_data}) 
    
    elif account_type in ['Expense', 'Asset']:
        # This is a debit entry (Expense/Asset acquisition)
        
        # --- Rule 1: PURCHASE INVOICE RECEIVED (Credit Purchase) ---
        if tracking_data.get('invoice_type') == 'purchase' and tracking_data.get('invoice_received') == True:
            # Dr Purchase/Expense/Asset, Cr Creditors (Payables) = total_amount (Rule 1)
            # This applies for all Expense/Asset tracked purchases (e.g. Purchases A/c or Furniture A/c)
            
            new_entries.append({'Account': account, 'Type': account_type, 'Debit': base_amount, 'Credit': 0, 'Qty': qty if qty > 1 else None, **common_data})
            if sgst_amount > 0: new_entries.append({'Account': 'Input SGST', 'Type': 'Asset', 'Debit': sgst_amount, 'Credit': 0, **common_data})
            if cgst_amount > 0: new_entries.append({'Account': 'Input CGST', 'Type': 'Asset', 'Debit': cgst_amount, 'Credit': 0, **common_data})
            if discount_amount > 0: 
                 new_entries.append({'Account': 'Discount Received', 'Type': 'Income', 'Debit': 0, 'Credit': discount_amount, **common_data})
                 
            # Crediting Creditors (Payables)
            new_entries.append({'Account': 'Creditors (Payables)', 'Type': 'Liability', 'Debit': 0, 'Credit': total_amount, **common_data})
        
        # --- Standard Payment (Credit is Cash/Bank) ---
        else:
            # Dr Purchase/Expense/Asset, Cr Cash/Bank
            new_entries.append({'Account': account, 'Type': account_type, 'Debit': base_amount, 'Credit': 0, 'Qty': qty if qty > 1 else None, **common_data})
            if sgst_amount > 0: new_entries.append({'Account': 'Input SGST', 'Type': 'Asset', 'Debit': sgst_amount, 'Credit': 0, **common_data})
            if cgst_amount > 0: new_entries.append({'Account': 'Input CGST', 'Type': 'Asset', 'Debit': cgst_amount, 'Credit': 0, **common_data})
            new_entries.append({'Account': offset_account, 'Type': offset_account_type, 'Debit': 0, 'Credit': total_amount, **common_data})
            if discount_amount > 0: new_entries.append({'Account': 'Discount Received', 'Type': 'Income', 'Debit': 0, 'Credit': discount_amount, **common_data})
        
    elif account_type in ['Income', 'Liability', 'Capital']:
        
        # Check if it was handled as Investment above. Skip if it was.
        if account == "Owner's Investment":
            pass # Already handled as investment receipt
        
        # Rule 1: Explicitly map Owner's Investment receipt to Capital
        elif account == "Capital": 
            new_entries.append({'Account': offset_account, 'Type': offset_account_type, 'Debit': total_amount, 'Credit': 0, **common_data})
            new_entries.append({'Account': 'Capital', 'Type': 'Capital', 'Debit': 0, 'Credit': base_amount, 'Qty': qty if qty > 1 else None, **common_data})
            
        
        # --- MODIFIED: Split entry if Advance is received ---
        elif payment_mode == "Advance" and advance_amount > 0:
             # Entry 1: Bank/Cash Dr (Advance portion)
             new_entries.append({'Account': 'Bank', 'Type': 'Asset', 'Debit': advance_amount, 'Credit': 0, **common_data})
             # Entry 2: Debtors Dr (Remaining portion)
             remaining = total_amount - advance_amount
             if remaining > 0:
                 new_entries.append({'Account': 'Debtors (Receivables)', 'Type': 'Asset', 'Debit': remaining, 'Credit': 0, **common_data})
        
        # --- ADDED: Invoice using Advance Adjustment ---
        elif account_type == 'Income' and advance_amount_used > 0 and payment_mode != "Advance Money Received":
             # 1. Debit "Advance Received" (Liability) to reduce liability
             adj_acc = "Advance Received"
             # Note: using advance_amount_used here, as final_advance_meta holds it too but clearer to be explicit
             new_entries.append({'Account': adj_acc, 'Type': 'Liability', 'Debit': advance_amount_used, 'Credit': 0, **common_data})
             
             # 2. Debit Debtors (Remaining) or Bank if payment_mode is immediate?
             # If it's a mix of advance used and real payment (Cash/Bank), we need to split.
             # The remaining amount is calculated by total_amount - advance_amount_used
             remaining_to_be_debited = total_amount - advance_amount_used
             
             if remaining_to_be_debited > 0:
                  # If the payment mode is NOT a credit mode (meaning Cash/Bank), debit Cash/Bank for the remaining.
                  if not is_credit_mode:
                     new_entries.append({'Account': offset_account, 'Type': offset_account_type, 'Debit': remaining_to_be_debited, 'Credit': 0, **common_data})
                  # If the payment mode IS a credit mode, debit Debtors for the remaining.
                  else: 
                     new_entries.append({'Account': 'Debtors (Receivables)', 'Type': 'Asset', 'Debit': remaining_to_be_debited, 'Credit': 0, **common_data})
        
        else:
             # Standard Entry (or Advance Money Received entry where Bank is Debit, Customer is Credit)
             if payment_mode == "Advance Money Received":
                  # Debit Bank (offset_account), Credit Customer (account)
                  cr_account = "Advance Received"
                  cr_type = "Liability"
                  
                  new_entries.append({'Account': offset_account, 'Type': offset_account_type, 'Debit': total_amount, 'Credit': 0, **common_data})
                  new_entries.append({'Account': cr_account, 'Type': cr_type, 'Debit': 0, 'Credit': base_amount, **common_data})
                  
                  # Skip standard loop
                  new_df = pd.DataFrame(new_entries)
                  # ... (merge logic below)
                  ALL_COLUMNS = st.session_state.journals.get(profile_id).columns.tolist()
                  for col in ALL_COLUMNS:
                        if col not in new_df.columns: new_df[col] = None 
                  new_df = new_df[ALL_COLUMNS] 
                  st.session_state.journals[profile_id] = pd.concat([journal_df, new_df], ignore_index=True)
                  save_journals()
                  return # Early exit for this special case

             else:
                  # Standard Income/Capital/Liability receipt or credit sale/loan
                  new_entries.append({'Account': offset_account, 'Type': offset_account_type, 'Debit': total_amount, 'Credit': 0, **common_data})
             
        if discount_amount > 0: new_entries.append({'Account': 'Discount Allowed', 'Type': 'Expense', 'Debit': discount_amount, 'Credit': 0, **common_data})
        new_entries.append({'Account': account, 'Type': account_type, 'Debit': 0, 'Credit': base_amount, 'Qty': qty if qty > 1 else None, **common_data})
        if sgst_amount > 0: new_entries.append({'Account': 'SGST Payable', 'Type': 'Liability', 'Debit': 0, 'Credit': sgst_amount, **common_data})
        if cgst_amount > 0: new_entries.append({'Account': 'CGST Payable', 'Type': 'Liability', 'Debit': 0, 'Credit': cgst_amount, **common_data})
    
    elif account_type == "Unknown":
        st.warning(f"Could not determine account type for '{account}' with description '{narration}'. Transaction skipped. Please create this account manually or adjust OCR parsing.")
        return 

    new_df = pd.DataFrame(new_entries)
    
    ALL_COLUMNS = st.session_state.journals.get(profile_id).columns.tolist()
    for col in ALL_COLUMNS:
        if col not in new_df.columns:
            new_df[col] = None 
    new_df = new_df[ALL_COLUMNS] 

    st.session_state.journals[profile_id] = pd.concat([journal_df, new_df], ignore_index=True)
    
    # Update tracking file if successful
    if tracking_number:
        update_tracking_sequence_from_string(tracking_number)
        
    save_journals()

if __name__ == "__main__":
    main()