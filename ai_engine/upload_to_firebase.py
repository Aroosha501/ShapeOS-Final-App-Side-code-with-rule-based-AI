import pandas as pd
import pickle
from firebase_admin import credentials, initialize_app, db


cred = credentials.Certificate("path/to/your-firebase-adminsdk.json")  
initialize_app(cred, {
    'databaseURL': 'https://your-firebase-database-url.firebaseio.com/'  
})


with open("energy_model.pkl", "rb") as f:  
    model = pickle.load(f)


data = pd.read_csv("iotdata.csv")  


features = ['current', 'energy', 'voltage', 'isOn', 'power', 'hour']  
X = data[features]


data['recommendation'] = model.predict(X)


ref = db.reference('recommendations')  


recommendations = {}
for _, row in data.iterrows():
    device = str(row['device'])  
    recommendations[device] = {
        'current': float(row['current']),
        'energy': float(row['energy']),
        'voltage': float(row['voltage']),
        'isOn': bool(row['isOn']),
        'power': float(row['power']),
        'hour': int(row['hour']),
        'date': row['date'],
        'recommendation': float(row['recommendation'])
    }


ref.set(recommendations)

print("✅ AI recommendations uploaded to Firebase successfully!")
