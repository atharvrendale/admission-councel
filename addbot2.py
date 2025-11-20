import re
import random
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
import numpy as np
from flask import Flask, request, jsonify

app = Flask(__name__)


# ---------------------------
# 🎓 Smart Admission Chatbot v4.0 by Atharv
# ---------------------------

# Load college dataset
df_colleges = pd.read_csv(r"C:\Users\athar\OneDrive\Desktop\final yr\engineering_admission_data (2).csv")
df_colleges['college_name'] = df_colleges['college_name'].str.lower()  # lowercase for matching

vulgar_words = [
    "fuck", "shit", "bitch", "bastard", "asshole", "dick", "piss", "cunt",
    "bloody", "sex", "porn", "boobs", "nude", "suck", "dumbass", "retard"
]

motivational_quotes = [
    "🌟 Keep pushing forward — success is closer than you think!",
    "💪 Every expert was once a beginner.",
    "🚀 Don’t give up! Your dreams are valid.",
    "🔥 Hard work beats talent when talent doesn’t work hard."
]

jokes = [
    "😂 Why did the computer show up late to class? Because it had a hard drive!",
    "🤣 What do you call an educated tube? A graduated cylinder!",
    "😄 Why was the math book sad? Because it had too many problems!"
]

user_name = None
last_topic = None

# ---------------------------
# Helper functions
# ---------------------------

def contains_vulgarity(text):
    return any(re.search(rf"\b{word}\b", text.lower()) for word in vulgar_words)

def get_college_info(college_query):
    college_query = college_query.lower()
    matched = df_colleges[df_colleges['college_name'].str.contains(college_query)]
    if not matched.empty:
        college = matched.iloc[0]  # pick first match
        return (f"✅ {college['info']}\n📍 {college['location']}\n"
                f"💰 Fees: {college['fees']}\n🏠 Hostel: {college['hostel']}\n💼 Placements: {college['placements']}")
    return None

# ---------------------------
# Main chatbot reply function
# ---------------------------

def chatbot_reply(user_input):
    global user_name, last_topic
    user_input = user_input.lower().strip()

    # Vulgarity detection
    if contains_vulgarity(user_input):
        return "⚠️ Please avoid using such words. Let's keep things respectful 🙂."

    # Name detection
    name_patterns = [
        r"i am ([a-zA-Z ]+)", r"i'm ([a-zA-Z ]+)", r"im ([a-zA-Z ]+)",
        r"my name is ([a-zA-Z ]+)", r"this side ([a-zA-Z ]+)", r"myself ([a-zA-Z ]+)"
    ]
    for pattern in name_patterns:
        match = re.search(pattern, user_input)
        if match:
            user_name = match.group(1).title()
            return f"Hi {user_name}! 👋 How can I help you with admissions today?"

    # Greetings
    if any(word in user_input for word in ["hi", "hello", "hey"]):
        if user_name:
            return f"Hey {user_name}! 😊 How can I assist you with your college search?"
        else:
            return random.choice([
                "Hey there! 👋 Looking for admission info?",
                "Hello! 😊 How can I help you with your college planning?",
                "Hi! What college are you interested in?"
            ])

    # Admission process explanations
    if "admission process" in user_input:
        return (
            "🎓 The admission process usually includes:\n"
            "1️⃣ Appear for MHT-CET exam.\n"
            "2️⃣ Register on the DTE Maharashtra website.\n"
            "3️⃣ Fill the CAP (Centralized Admission Process) form.\n"
            "4️⃣ Choose your preferred colleges & branches.\n"
            "5️⃣ Wait for seat allotment and confirm admission.\n"
            "Do you want me to explain the CAP rounds?"
        )

    if "cap round" in user_input:
        return (
            "🔄 CAP (Centralized Admission Process) Rounds are the seat allocation rounds conducted by DTE.\n"
            "- Round 1: Based on your preferences and merit.\n"
            "- Round 2: You can change preferences.\n"
            "- Round 3: Final round for remaining seats.\n"
            "After this, spot admission may open if seats remain."
        )

    if "documents" in user_input:
        return (
            "📁 Required documents for admission:\n"
            "- MHT-CET Scorecard\n"
            "- 10th & 12th Marksheet\n"
            "- Domicile Certificate\n"
            "- Caste Certificate (if applicable)\n"
            "- Passport size photos\n"
            "- Aadhar Card copy"
        )

    if "fees" in user_input or "hostel" in user_input or "placements" in user_input:
        college_response = get_college_info(user_input)
        if college_response:
            last_topic = user_input
            return college_response
        else:
            return "Please mention the correct college name for details."

    # Personalized follow-up
    if "tell me more" in user_input or "more info" in user_input:
        if last_topic:
            college_response = get_college_info(last_topic)
            if college_response:
                return college_response
        return "Please mention which college you want more info about."

    # Percentile / Branch discussions
    percentile_match = re.search(r"\b(\d{2,3})\s*percentile\b", user_input)
    if percentile_match:
        percentile = int(percentile_match.group(1))
        # Example suggestion logic
        eligible = df_colleges[df_colleges['min_percentile'] <= percentile] if 'min_percentile' in df_colleges.columns else df_colleges
        suggestions = ", ".join(eligible['college_name'].head(5).str.title())
        return f"🎯 Based on your percentile, you may consider: {suggestions}. Which branch do you prefer?"

    if "branch" in user_input:
        return "Sure! Which branch are you interested in — CSE, IT, Mechanical, Civil, or Electrical?"

    # Fun interactions
    if "joke" in user_input:
        return random.choice(jokes)
    if "motivate" in user_input or "motivation" in user_input:
        return random.choice(motivational_quotes)

    # Farewells
    if "bye" in user_input:
        return f"Bye{', ' + user_name if user_name else ''}! 👋 Wishing you all the best for your admissions!"

    if "thank" in user_input:
        return "You're most welcome! 🙌 I’m glad I could help."

    # Default fallback
    return "Hmm 🤔 I didn’t quite get that. You can ask about college location, fees, hostel, placements, or admission process!"

# ---------------------------
# 💬 Run Chatbot Interaction
# ---------------------------
print("🤖 Chatbot: Hi! I’m your Admission Assistant. Ask me about colleges, locations, or admission process!\n")

while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        print("Bot: Bye! 👋 Have a great day ahead.")
        break
    response = chatbot_reply(user_input)
    print("Bot:", response)
