def get_recommendations(patient: dict, risk_prob: float) -> list[str]:
    tips = []

    if patient["BMI"] >= 30:
        tips.append("Your BMI indicates obesity. Even a 5–10% weight reduction can significantly lower diabetes risk.")
    elif patient["BMI"] >= 25:
        tips.append("You're in the overweight range. Regular exercise and a balanced diet can help bring BMI to a healthy level.")

    if patient["HighBP"] == 1:
        tips.append("High blood pressure is a known diabetes risk factor. Monitor it regularly and reduce sodium intake.")

    if patient["HighChol"] == 1:
        tips.append("High cholesterol increases cardiovascular risk alongside diabetes. Consider a low-saturated-fat diet.")

    if patient["Smoker"] == 1:
        tips.append("Smoking raises insulin resistance. Quitting smoking is one of the highest-impact changes you can make.")

    if patient["PhysActivity"] == 0:
        tips.append("No recent physical activity detected. Aim for at least 150 minutes of moderate exercise per week.")

    if patient["Fruits"] == 0 and patient["Veggies"] == 0:
        tips.append("Low fruit and vegetable intake is linked to poor metabolic health. Try to include them in every meal.")
    elif patient["Fruits"] == 0:
        tips.append("Adding daily fruit intake can improve fiber and antioxidant levels.")
    elif patient["Veggies"] == 0:
        tips.append("Daily vegetables provide essential nutrients that support blood sugar regulation.")

    if patient["HvyAlcoholConsump"] == 1:
        tips.append("Heavy alcohol use can cause blood sugar swings and liver stress. Consider reducing intake.")

    if patient["MentHlth"] >= 14:
        tips.append("Frequent poor mental health days can elevate cortisol, which affects blood sugar. Consider speaking to a counselor.")

    if patient["PhysHlth"] >= 14:
        tips.append("Frequent physical health issues may indicate underlying conditions worth discussing with your doctor.")

    if patient["GenHlth"] >= 4:
        tips.append("You rated your general health as poor or fair. A full health check-up is strongly recommended.")

    if patient["NoDocbcCost"] == 1:
        tips.append("If cost is a barrier to care, look into community health centers or government health programs in your area.")

    if not tips:
        tips.append("Your lifestyle indicators look reasonable. Keep up regular check-ups and maintain your current habits.")

    return tips
