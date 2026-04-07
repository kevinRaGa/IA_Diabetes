import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from xgboost import XGBClassifier

# Carga dataset de entrenamiento
df = pd.read_csv('db/diabetes_mexico_limpio.csv')
X = df.drop('diagnostico', axis=1)
y = df['diagnostico']

categorical_cols = ['sexo']
numerical_cols = ['edad','peso','estatura','ac_urico','albu','col_hdl','col_ldl','colest','creat','glu_suero','insulina','trig','ponde_venosa','estrato','est_sel','imc']

x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=True)

encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
scaler = StandardScaler()

x_train[categorical_cols] = encoder.fit_transform(x_train[categorical_cols])
x_test[categorical_cols] = encoder.transform(x_test[categorical_cols])

x_train[numerical_cols] = scaler.fit_transform(x_train[numerical_cols])
x_test[numerical_cols] = scaler.transform(x_test[numerical_cols])

# Carga casos prueba
casos = pd.read_csv('db/casos_prueba.csv')
X_casos = casos.drop('diagnostico', axis=1)
y_casos = casos['diagnostico']

X_casos[categorical_cols] = encoder.transform(X_casos[categorical_cols])
X_casos[numerical_cols] = scaler.transform(X_casos[numerical_cols])

# 1) XGBoost
xgb_model = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss')
xgb_model.fit(x_train, y_train)
xgb_pred = xgb_model.predict(X_casos)

xgb_accuracy = accuracy_score(y_casos, xgb_pred) * 100
xgb_precision = precision_score(y_casos, xgb_pred, average='binary', zero_division=0)
xgb_recall = recall_score(y_casos, xgb_pred, average='binary', zero_division=0)
xgb_f1 = f1_score(y_casos, xgb_pred, average='binary', zero_division=0)

print('='*60)
print('XGBClassifier metrics')
print('='*60)
print(f'Accuracy: {xgb_accuracy:.2f}%')
print(f'Precision: {xgb_precision:.4f}')
print(f'Recall: {xgb_recall:.4f}')
print(f'F1-score: {xgb_f1:.4f}')
print('\nClassification report:\n', classification_report(y_casos, xgb_pred, zero_division=0))

# 2) RandomForest
rf_model = RandomForestClassifier(random_state=42, n_estimators=100)
rf_model.fit(x_train, y_train)
rf_pred = rf_model.predict(X_casos)

rf_accuracy = accuracy_score(y_casos, rf_pred) * 100
rf_precision = precision_score(y_casos, rf_pred, average='binary', zero_division=0)
rf_recall = recall_score(y_casos, rf_pred, average='binary', zero_division=0)
rf_f1 = f1_score(y_casos, rf_pred, average='binary', zero_division=0)

print('\n' + '='*60)
print('RandomForestClassifier metrics')
print('='*60)
print(f'Accuracy: {rf_accuracy:.2f}%')
print(f'Precision: {rf_precision:.4f}')
print(f'Recall: {rf_recall:.4f}')
print(f'F1-score: {rf_f1:.4f}')
print('\nClassification report:\n', classification_report(y_casos, rf_pred, zero_division=0))

# Comparación final
eval_df = pd.DataFrame({
    'Model': ['XGBClassifier', 'RandomForestClassifier'],
    'Accuracy (%)': [xgb_accuracy, rf_accuracy],
    'Precision': [xgb_precision, rf_precision],
    'Recall': [xgb_recall, rf_recall],
    'F1': [xgb_f1, rf_f1]
})
print('\n' + '='*60)
print('Comparison table')
print('='*60)
print(eval_df.to_string(index=False))

# Guardar resultados
detalle = casos.copy()
detalle['xgb_prediccion'] = xgb_pred
detalle['rf_prediccion'] = rf_pred
detalle['xgb_correcto'] = (detalle['diagnostico'] == detalle['xgb_prediccion']).astype(int)
detalle['rf_correcto'] = (detalle['diagnostico'] == detalle['rf_prediccion']).astype(int)

detalle.to_csv('db/casos_prueba_resultados.csv', index=False)
print('\nGuardado db/casos_prueba_resultados.csv')
print('\nResultados detallados de casos de prueba:')
print(detalle[['diagnostico','xgb_prediccion','rf_prediccion','xgb_correcto','rf_correcto']])