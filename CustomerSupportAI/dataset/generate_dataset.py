import os
import random
import pandas as pd
from datetime import datetime, timedelta

# Get project root (parent directory of dataset directory)
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dataset_dir = os.path.join(project_root, "dataset")
# Create directory if not exists
os.makedirs(dataset_dir, exist_ok=True)

# Seed for reproducibility
random.seed(42)

# Templates for each category with their normal priority distribution
# (Template, Priority Distribution [High, Medium, Low])
TEMPLATES = {
    "Technical Issue": [
        ("The website is down and throwing a {code} error when I try to open the dashboard.", [0.8, 0.2, 0.0]),
        ("I encountered a critical crash while trying to export my reports. Please fix this bug.", [0.5, 0.5, 0.0]),
        ("My database integration is failing with a timeout error: {error_msg}.", [0.7, 0.3, 0.0]),
        ("The API endpoints are extremely slow, returning response times of over {time} seconds.", [0.4, 0.6, 0.0]),
        ("I am getting a syntax error on line {line} when running the latest update.", [0.1, 0.7, 0.2]),
        ("Is there a known service outage? None of our users can access the app features.", [0.9, 0.1, 0.0]),
        ("The app keeps crashing on iOS when I tap the dashboard tab. Please debug this.", [0.3, 0.6, 0.1]),
        ("I found a bug in the settings page where it doesn't save the dark mode preference.", [0.0, 0.3, 0.7]),
        ("The server log shows a database connection pool depletion error. Urgent attention needed.", [0.9, 0.1, 0.0]),
        ("How do I configure the webhook integration for my custom domain?", [0.0, 0.4, 0.6]),
        ("My screen goes blank when I click on the analytics tab.", [0.3, 0.6, 0.1]),
        ("I cannot upload files larger than {size}. Is there a system limitation?", [0.1, 0.5, 0.4]),
        ("The system is unresponsive and all requests are failing.", [0.95, 0.05, 0.0]),
        ("Where can I find the API documentation for setting up authentication?", [0.0, 0.1, 0.9]),
        ("The page layout is distorted on mobile devices. The text overlaps.", [0.0, 0.3, 0.7]),
    ],
    "Payment Problem": [
        ("I was double-billed for my subscription this month. Please investigate order {order_id}.", [0.8, 0.2, 0.0]),
        ("My credit card was declined multiple times although there are sufficient funds.", [0.4, 0.6, 0.0]),
        ("I noticed an unauthorized charge of {amount} on my bank statement from your company.", [0.9, 0.1, 0.0]),
        ("Why was I charged {amount} when my plan is supposed to be free trial?", [0.5, 0.5, 0.0]),
        ("Can I get an invoice for my payment on {date}? My accounting department needs it.", [0.0, 0.2, 0.8]),
        ("My account has been suspended due to a payment failure, but I updated my card details.", [0.8, 0.2, 0.0]),
        ("I want to update my billing information. How do I change my credit card details?", [0.0, 0.3, 0.7]),
        ("Does your payment gateway support Google Pay or Apple Pay in Europe?", [0.0, 0.1, 0.9]),
        ("My transactions are failing with payment error code {code}. What does this mean?", [0.3, 0.6, 0.1]),
        ("I was charged taxes even though my organization is tax-exempt. Here is our certificate.", [0.2, 0.6, 0.2]),
        ("I paid for the premium plan but my account is still showing the basic status.", [0.7, 0.3, 0.0]),
        ("The promo code {promo} is not applying the discount at checkout. Please help.", [0.1, 0.4, 0.5]),
        ("Can you split my subscription payment between two different credit cards?", [0.0, 0.2, 0.8]),
        ("I am unable to remove my old credit card from the payment settings screen.", [0.1, 0.4, 0.5]),
        ("I received a notification of automated renewal payment, but I wanted to cancel first.", [0.4, 0.5, 0.1]),
    ],
    "Delivery Issue": [
        ("My package with tracking number {tracking_id} was marked as delivered, but I haven't received it.", [0.8, 0.2, 0.0]),
        ("The shipment is delayed. It has been stuck at the sorting facility for {days} days.", [0.2, 0.7, 0.1]),
        ("I received a damaged item. The box was torn and the product inside is broken.", [0.5, 0.4, 0.1]),
        ("I need to change my shipping address for order {order_id} before it ships out.", [0.6, 0.4, 0.0]),
        ("Where is my order? The expected delivery date was yesterday and it has not arrived.", [0.3, 0.6, 0.1]),
        ("I received the wrong items in my package. I ordered a {item_a} but got a {item_b}.", [0.4, 0.5, 0.1]),
        ("The tracking link provided in the email is not working and shows an invalid page.", [0.0, 0.4, 0.6]),
        ("Do you ship to military bases or international PO boxes?", [0.0, 0.1, 0.9]),
        ("Can I schedule a specific delivery window for my package next week?", [0.0, 0.3, 0.7]),
        ("Only half of my order was delivered. The other items are missing from the box.", [0.6, 0.3, 0.1]),
        ("The delivery driver left the package in the rain and the contents are ruined.", [0.6, 0.3, 0.1]),
        ("How can I track my shipment? I did not receive a tracking number.", [0.0, 0.3, 0.7]),
        ("My package was returned to the sender. Can you please reship it to my office address?", [0.3, 0.6, 0.1]),
        ("I want to add special delivery instructions for the courier.", [0.0, 0.1, 0.9]),
        ("Why does my tracking status say 'Address Undeliverable'? It is correct.", [0.3, 0.6, 0.1]),
    ],
    "Account Access": [
        ("I forgot my password and the reset link is not arriving in my email inbox.", [0.6, 0.4, 0.0]),
        ("My account has been locked due to too many failed login attempts. Help!", [0.7, 0.3, 0.0]),
        ("I think my account was hacked. I see logins from unknown locations.", [0.95, 0.05, 0.0]),
        ("I lost my 2FA authentication device and cannot generate codes to log in.", [0.9, 0.1, 0.0]),
        ("I want to delete my account permanently and remove all my personal details.", [0.1, 0.4, 0.5]),
        ("How do I update my login email address? I no longer have access to my old email.", [0.5, 0.4, 0.1]),
        ("I am getting an 'Access Denied' error message when trying to view my profile page.", [0.3, 0.6, 0.1]),
        ("Can I share my login credentials with my team members or do they need separate accounts?", [0.0, 0.1, 0.9]),
        ("I want to enable two-factor authentication (2FA) for extra security. Where is the setting?", [0.0, 0.2, 0.8]),
        ("The login page is reloading indefinitely when I enter my correct password.", [0.5, 0.4, 0.1]),
        ("My IP address seems to be blocked from accessing the site. I get a 403 Forbidden error.", [0.7, 0.3, 0.0]),
        ("How do I log out of all active sessions on other devices?", [0.0, 0.2, 0.8]),
        ("I am unable to accept the organization invitation link; it says it has expired.", [0.2, 0.6, 0.2]),
        ("Is it possible to log in using our company SAML Single Sign-On (SSO)?", [0.1, 0.4, 0.5]),
        ("My user account role was changed accidentally and I lost admin privileges.", [0.7, 0.3, 0.0]),
    ],
    "Refund Request": [
        ("I want a full refund for order {order_id} because the product did not meet my expectations.", [0.3, 0.6, 0.1]),
        ("I cancelled my subscription last week, but I have not received my refund yet.", [0.4, 0.5, 0.1]),
        ("Can I get a refund? I accidentally bought the annual plan instead of the monthly plan.", [0.3, 0.6, 0.1]),
        ("The service was down for half the month. I demand a partial refund for the outage period.", [0.4, 0.5, 0.1]),
        ("Where is my money? It has been over {days} days since my refund request was approved.", [0.6, 0.4, 0.0]),
        ("I am eligible for your 30-day money-back guarantee. Please initiate my refund.", [0.2, 0.6, 0.2]),
        ("I was billed after my account cancellation. I want my money refunded immediately.", [0.7, 0.3, 0.0]),
        ("How long does it take for a refund to show up on my credit card statement?", [0.0, 0.2, 0.8]),
        ("My order was cancelled by the merchant, but I still see the charge. When will I get a refund?", [0.5, 0.4, 0.1]),
        ("Can the refund be credited back as store credit or discount coupons instead?", [0.0, 0.2, 0.8]),
        ("You promised a refund for the shipping fee since delivery was extremely late.", [0.2, 0.6, 0.2]),
        ("I want to dispute this charge and request a refund because the service is unusable.", [0.6, 0.4, 0.0]),
        ("I purchased this product by mistake. I have not opened the packaging. Can I get a refund?", [0.1, 0.6, 0.3]),
        ("The refund went to my expired card. How can I redirect it to my new bank account?", [0.3, 0.6, 0.1]),
        ("I did not sign up for this auto-renewal. Please cancel it and refund the charge.", [0.6, 0.3, 0.1]),
    ],
    "General Inquiry": [
        ("What are your business hours and customer support availability during holidays?", [0.0, 0.1, 0.9]),
        ("Do you offer special discounts for educational institutions, non-profits, or students?", [0.0, 0.2, 0.8]),
        ("Can you provide me with a list of features included in the enterprise tier?", [0.0, 0.3, 0.7]),
        ("Where is your company located? Do you have local offices in my city?", [0.0, 0.0, 1.0]),
        ("I want to partner with your company. Who can I contact for business development?", [0.0, 0.2, 0.8]),
        ("Do you have an affiliate program or referral rewards system for existing users?", [0.0, 0.1, 0.9]),
        ("Can I download your product brochure and pricing comparison sheet?", [0.0, 0.1, 0.9]),
        ("Are your services compliant with GDPR and HIPAA regulations?", [0.1, 0.4, 0.5]),
        ("How does your subscription model compare to your competitor's offering?", [0.0, 0.2, 0.8]),
        ("Do you offer live training webinars or video tutorials for onboarding?", [0.0, 0.1, 0.9]),
        ("I have some feedback about the user experience of the new dashboard interface.", [0.0, 0.2, 0.8]),
        ("Is there a physical store where I can view your products in person?", [0.0, 0.0, 1.0]),
        ("Could you explain the difference between the Basic and Pro plans?", [0.0, 0.1, 0.9]),
        ("Do you plan to release a desktop application for macOS and Windows soon?", [0.0, 0.2, 0.8]),
        ("Where can I read reviews or testimonials from other enterprise customers?", [0.0, 0.1, 0.9]),
    ]
}

# Vocabulary for filling placeholders
VOCAB = {
    "code": ["500 Internal Server", "404 Not Found", "503 Service Unavailable", "502 Bad Gateway", "400 Bad Request"],
    "error_msg": ["Connection timed out", "SSL Handshake failed", "NullPointerException", "Broken pipe", "Access denied for user 'admin'"],
    "time": ["5", "10", "15", "30", "45"],
    "line": ["42", "108", "256", "12", "79", "315"],
    "size": ["10MB", "25MB", "50MB", "100MB", "500MB"],
    "order_id": ["ORD-2026-9832", "TXN-839201", "ORDER-77492", "ID-9081273", "INV-6652"],
    "amount": ["$49.00", "$99.99", "$299.00", "$15.00", "$150.00"],
    "date": ["May 15th", "last Monday", "yesterday", "April 30", "the 1st of this month"],
    "promo": ["SAVE50", "WELCOME20", "BLACKFRIDAY", "SPRINGCLEAN", "DISCOUNT10"],
    "tracking_id": ["USPS-984210984", "FEDEX-839210", "DHL-7739281", "UPS-0012A34", "TRACK-9021"],
    "days": ["3", "5", "7", "10", "14", "30"],
    "item_a": ["leather wallet", "wireless headphones", "ergonomic office chair", "mechanical keyboard", "charging stand"],
    "item_b": ["plastic phone case", "wired earbuds", "cheap wooden stool", "rubber membrane keyboard", "faulty USB cable"]
}

def fill_template(template):
    # Find placeholders
    placeholders = [word.strip("{}") for word in template.split() if word.startswith("{") and word.endswith("}")]
    # Replace them with random choices from vocab
    text = template
    for p in placeholders:
        # Clean clean punctuation if template has things like {order_id}. or {amount}?
        p_clean = p.rstrip(".,?!:;")
        if p_clean in VOCAB:
            text = text.replace("{" + p_clean + "}", random.choice(VOCAB[p_clean]))
    return text

def generate_data(num_samples_per_category=150):
    data = []
    ticket_id_counter = 10001
    
    categories = list(TEMPLATES.keys())
    
    # Base timestamp: 30 days ago
    start_date = datetime.now() - timedelta(days=30)
    
    for category in categories:
        templates = TEMPLATES[category]
        for _ in range(num_samples_per_category):
            # Pick a random template from this category
            template_tuple = random.choice(templates)
            template_str, priority_dist = template_tuple
            
            # Fill the template
            ticket_text = fill_template(template_str)
            
            # Determine Priority based on distribution [High, Medium, Low]
            priority_choice = random.choices(["High", "Medium", "Low"], weights=priority_dist, k=1)[0]
            
            # Generate random timestamp within the last 30 days
            random_secs = random.randint(0, 30 * 24 * 60 * 60)
            ticket_time = start_date + timedelta(seconds=random_secs)
            ticket_time_str = ticket_time.strftime("%Y-%m-%d %H:%M:%S")
            
            data.append({
                "ticket_id": f"TCK-{ticket_id_counter}",
                "ticket_text": ticket_text,
                "category": category,
                "priority": priority_choice,
                "timestamp": ticket_time_str
            })
            ticket_id_counter += 1
            
    df = pd.DataFrame(data)
    # Shuffle the dataset
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df

if __name__ == "__main__":
    print("Generating synthetic tickets dataset...")
    df = generate_data(num_samples_per_category=160) # 160 * 6 = 960 tickets
    csv_path = os.path.join(dataset_dir, "tickets_dataset.csv")
    df.to_csv(csv_path, index=False)
    print(f"Dataset generated and saved successfully to {csv_path}!")
    print(f"Total rows: {len(df)}")
    print("\nCategory counts:\n", df["category"].value_counts())
    print("\nPriority counts:\n", df["priority"].value_counts())
