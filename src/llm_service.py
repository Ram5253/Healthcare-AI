import os
from google import genai
from dotenv import load_dotenv

load_dotenv()

_client = None


def _get_client():
    global _client
    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError("GEMINI_API_KEY not set in .env file.")
        _client = genai.Client(api_key=api_key)
    return _client


def explain_prediction(patient: dict, risk_prob: float, recommendations: list[str]) -> str:
    """
    Ask Gemini to explain the prediction result in plain English
    suitable for a healthcare provider to share with a patient.
    """
    risk_label = "high" if risk_prob >= 0.5 else "low"
    rec_text = "\n".join(f"- {r}" for r in recommendations)

    prompt = f"""
You are a medical assistant helping a healthcare provider explain a diabetes risk assessment to a patient.

Patient profile:
- BMI: {patient['BMI']}
- Age group: {patient['Age']} (1=18-24, 13=80+)
- High Blood Pressure: {'Yes' if patient['HighBP'] else 'No'}
- High Cholesterol: {'Yes' if patient['HighChol'] else 'No'}
- Smoker: {'Yes' if patient['Smoker'] else 'No'}
- Physically Active: {'Yes' if patient['PhysActivity'] else 'No'}
- General Health (1=Excellent, 5=Poor): {patient['GenHlth']}
- Poor Mental Health Days: {patient['MentHlth']}
- Poor Physical Health Days: {patient['PhysHlth']}

Prediction: {risk_label} diabetes risk ({risk_prob:.1%} probability)

Recommendations flagged:
{rec_text}

Write a short, clear explanation (3–4 sentences) in plain English — no bullet points, no medical jargon. 
Explain what the risk score means, which factors are contributing most, and what the patient should focus on.
Do not mention the model or AI. Write as if a doctor is speaking directly to the patient.
""".strip()

    for attempt in range(2):
        try:
            client = _get_client()
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )
            return response.text.strip()
        except Exception as e:
            last_error = e
            if attempt == 0:
                import time
                time.sleep(3)
    return f"AI explanation unavailable: {str(last_error)}"
 