from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib

app = Flask(__name__)
CORS(app) # للسماح باستقبال الطلبات من أي موقع

# تحميل الموديل والملفات الأساسية
try:
    model = joblib.load('gb_model.pkl')
    scaler = joblib.load('scaler.pkl')
    model_columns = joblib.load('model_columns.pkl')
except Exception as e:
    print(f"Error loading model files: {e}")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # استلام البيانات كـ JSON
        data = request.get_json()
        
        # تحويل البيانات إلى DataFrame سطر واحد
        df = pd.DataFrame([data])
        
        # معالجة البيانات بنفس طريقة التدريب
        df['funding_amount_usd_log'] = np.log1p(float(df['funding_amount_usd'][0]))
        df['ecosystem_support'] = float(df['mentorship_support'][0]) + float(df['incubation_support'][0])
        
        # حذف الأعمدة الأصلية التي تم استبدالها
        df = df.drop(columns=['funding_amount_usd', 'mentorship_support', 'incubation_support'])
        
        # عمل One-Hot Encoding
        df_encoded = pd.get_dummies(df)
        
        # مطابقة أعمدة الإدخال بأعمدة الموديل (لتعويض أي أعمدة ناقصة بأصفار)
        df_encoded = df_encoded.reindex(columns=model_columns, fill_value=0)
        
        # التطبيع
        X_scaled = scaler.transform(df_encoded)
        
        # التوقع
        prediction = model.predict(X_scaled)[0]
        probability = model.predict_proba(X_scaled)[0][1] # نسبة النجاح
        
        # تجهيز الرد
        result = {
            "prediction": int(prediction), # 1 ناجح, 0 فاشل
            "probability": round(float(probability) * 100, 2), # النسبة المئوية
            "status": "success"
        }
        return jsonify(result)
        
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)