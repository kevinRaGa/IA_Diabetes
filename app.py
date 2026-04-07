from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
from flask_cors import CORS

app = Flask(__name__)
CORS(app)
# Cargar el modelo entrenado
model = joblib.load('modelos\diabetes_rfv1.pkl')
# Cargar el encoder
encoder = joblib.load('modelos/encoder.pkl')
# Cargar el scaler
scaler = joblib.load('modelos/scaler.pkl')

ORDENAMIENTO = ['sexo', 'edad', 'peso', 'estatura','ac_urico','albu' 'col_hdl', 'col_ldl', 'colest', 'creat', 'glu_suero', 'insulina', 'trig','ponde_venosa','estrato','est_sel', 'imc', 'homa_ir','sindrome_metabolico']
@app.route('/')
def home():
    return render_template('index.html')
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data=request.get_json()
        # Add missing features with default values
        data['ac_urico'] = 0
        data['albu'] = 0
        data['ponde_venosa'] = 0
        data['estrato'] = 0
        data['est_sel'] = 0
        dfInput = pd.DataFrame([data])
        catcols = ['sexo']
        dfInput[catcols] = encoder.transform(dfInput[catcols])
        numcols = ['edad', 'peso', 'estatura', 'ac_urico', 'albu', 'col_hdl', 'col_ldl', 'colest', 'creat', 'glu_suero', 'insulina', 'trig', 'ponde_venosa', 'estrato', 'est_sel', 'imc']
        dfInput[numcols] = scaler.transform(dfInput[numcols])
        prediction = model.predict(dfInput)[0]
        results = 'PositivoDiabetes' if prediction == 1 else 'NegativoDiabetes'
        return jsonify({'status': 'success', 'prediction': int(prediction), 'results': results})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})
    
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=7860)
        