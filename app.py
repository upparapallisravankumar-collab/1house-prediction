from flask import Flask, render_template, request
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Load the trained model with error handling
try:
    model_path = 'housing_price_model.pkl'
    if os.path.exists(model_path):
        model = joblib.load(model_path)
        print("Model loaded successfully")
    else:
        raise FileNotFoundError(f"Model file not found at {model_path}")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# Valid state_city combinations
state_city_list = sorted([
    'andhra pradesh_vijayawada', 'assam_guwahati', 'bihar_gaya', 'bihar_patna',
    'chhattisgarh_bilaspur', 'chhattisgarh_raipur', 'delhi_new delhi', 'delhi_dwarka',
    'gujarat_ahmedabad', 'gujarat_surat', 'haryana_faridabad', 'haryana_gurgaon',
    'jharkhand_jamshedpur', 'jharkhand_ranchi', 'karnataka_bangalore',
    'karnataka_mangalore', 'karnataka_mysore', 'kerala_kochi', 'kerala_trivandrum',
    'madhya pradesh_bhopal', 'madhya pradesh_indore', 'maharashtra_mumbai',
    'maharashtra_pune', 'odisha_bhubaneswar', 'odisha_cuttack',
    'punjab_amritsar', 'punjab_ludhiana', 'rajasthan_jaipur', 'rajasthan_jodhpur',
    'tamil nadu_chennai', 'tamil nadu_coimbatore', 'telangana_hyderabad',
    'telangana_warangal', 'uttar pradesh_lucknow', 'uttar pradesh_noida',
    'uttarakhand_dehradun', 'uttarakhand_haridwar', 'west bengal_durgapur',
    'west bengal_kolkata', 'west bengal_silchar'
])

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    error = None

    if request.method == 'POST':
        if model is None:
            error = "Model not available. Please check if the model file exists."
        else:
            try:
                # Extract form data
                data = {
                    'Property_Type': request.form.get('property_type'),
                    'BHK': int(request.form.get('bhk')),
                    'Furnished_Status': request.form.get('furnished_status'),
                    'Floor_No': int(request.form.get('floor_no')),
                    'Total_Floors': int(request.form.get('total_floors')),
                    'Age_of_Property': int(request.form.get('age_of_property')),
                    'Public_Transport_Accessibility': request.form.get('transport_access'),
                    'Parking_Space': request.form.get('parking'),
                    'Security': request.form.get('security'),
                    'Owner_Type': request.form.get('owner_type'),
                    'Availability_Status': request.form.get('availability'),
                    'Price_for_Area': float(request.form.get('price_for_area')),
                    'School_and_Hospitals': int(request.form.get('school_and_hospital')),
                    'State_City': request.form.get('state_city'),
                    'Facing': request.form.get('facing'),
                    'clubhouse': 1 if request.form.get('clubhouse') == 'on' else 0,
                    'garden': 1 if request.form.get('garden') == 'on' else 0,
                    'gym': 1 if request.form.get('gym') == 'on' else 0,
                    'playground': 1 if request.form.get('playground') == 'on' else 0,
                    'pool': 1 if request.form.get('pool') == 'on' else 0
                }

                # Prepare DataFrame for prediction
                input_df = pd.DataFrame([data])

                # Predict
                prediction = model.predict(input_df)[0]

            except Exception as e:
                error = f"Prediction failed: {str(e)}"

    return render_template(
        'index.html',
        state_city_list=state_city_list,
        prediction=prediction,
        error=error
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=9000, debug=False)