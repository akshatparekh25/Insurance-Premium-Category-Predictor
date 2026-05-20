import pickle
import pandas as pd
# Step1 : Importing Ml model
with open('model/model.pkl','rb') as f:
    model=pickle.load(f)

# Get class labels from (important for matching probabilities to class names)
class_labels=model.classes_.tolist()

def predict_output(user_input: dict):

    df=pd.DataFrame([user_input])

    predicted_class=model.predict(df)[0]

    #get probabilities for all classes
    probabilities=model.predict_proba(df)[0]
    confidence=max(probabilities)

    # Create mapping: {class_name: Probability}
    class_probs=dict(zip(class_labels,map(lambda p: round(p,4),probabilities)))

    return {
        "predicted_category": predicted_class,
        "confidence": round(confidence,4),
        "class_probabilities":class_probs
    }

