import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import (mean_squared_error, mean_absolute_error, 
                             r2_score, mean_absolute_percentage_error)
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*80)
print("análise de predição de consumo de açúcar")
print("="*80)
print("\n")

print("1. carregando dataset...")
df = pd.read_csv('sugar_consumption_dataset.csv')

print(f"   ✓ dataset carregado com sucesso!")
print(f"   • amostras: {df.shape[0]}")
print(f"   • atributos: {df.shape[1]}")
print(f"   • memória: {df.memory_usage().sum() / 1024**2:.2f} MB\n")

print("2. análise exploratória dos dados")
print("-" * 80)

print("\n2.1 estrutura do dataset:")
print(df.info())

print("\n2.2 estatísticas descritivas:")
print(df.describe())

print("\n2.3 valores ausentes:")
missing = df.isnull().sum()
if missing.sum() > 0:
    print(missing[missing > 0])
else:
    print("   não há valores ausentes!")

print("\n2.4 Tipos de Dados:")
print(df.dtypes.value_counts())

print("\n\n3. pré-processamento dos dados")
print("-" * 80)

df_processed = df.copy()

df_processed = df_processed.fillna(df_processed.median(numeric_only=True))

categorical_cols = df_processed.select_dtypes(include=['object']).columns.tolist()
numerical_cols = df_processed.select_dtypes(include=['int64', 'float64']).columns.tolist()

print(f"\n   • colunas categóricas: {len(categorical_cols)}")
print(f"     {categorical_cols}")
print(f"\n   • colunas numéricas: {len(numerical_cols)}")

label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df_processed[col] = le.fit_transform(df_processed[col].astype(str))
    label_encoders[col] = le
    print(f"   codificado: {col} ({len(le.classes_)} categorias)")

target = 'Per_Capita_Sugar_Consumption'
features = [col for col in df_processed.columns if col != target]

X = df_processed[features]
y = df_processed[target]

print(f"\n   • variável alvo: {target}")
print(f"   • features: {len(features)} atributos")
print(f"   • distribuição do alvo:")
print(f"     - média: {y.mean():.2f}")
print(f"     - mediana: {y.median():.2f}")
print(f"     - std: {y.std():.2f}")
print(f"     - min: {y.min():.2f}")
print(f"     - max: {y.max():.2f}")

print("\n\n4. divisão dos dados")
print("-" * 80)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"   • conjunto de treino: {X_train.shape[0]} amostras ({X_train.shape[0]/len(X)*100:.1f}%)")
print(f"   • conjunto de teste: {X_test.shape[0]} amostras ({X_test.shape[0]/len(X)*100:.1f}%)")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"    dados normalizados com StandardScaler")

print("\n\n5. modelo 1: regressão linear")
print("=" * 80)

print("\n5.1 treinamento do modelo...")
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)
print("   modelo treinado com sucesso!")

y_pred_lr_train = lr_model.predict(X_train_scaled)
y_pred_lr_test = lr_model.predict(X_test_scaled)

print("\n5.2 métricas de desempenho:")
print("\n   conjunto de treino:")
print(f"   • R² Score: {r2_score(y_train, y_pred_lr_train):.4f}")
print(f"   • MAE (Mean Absolute Error): {mean_absolute_error(y_train, y_pred_lr_train):.4f}")
print(f"   • MSE (Mean Squared Error): {mean_squared_error(y_train, y_pred_lr_train):.4f}")
print(f"   • RMSE (Root Mean Squared Error): {np.sqrt(mean_squared_error(y_train, y_pred_lr_train)):.4f}")
print(f"   • MAPE (Mean Absolute Percentage Error): {mean_absolute_percentage_error(y_train, y_pred_lr_train):.2f}%")

print("\n   conjunto de teste:")
lr_r2 = r2_score(y_test, y_pred_lr_test)
lr_mae = mean_absolute_error(y_test, y_pred_lr_test)
lr_mse = mean_squared_error(y_test, y_pred_lr_test)
lr_rmse = np.sqrt(lr_mse)
lr_mape = mean_absolute_percentage_error(y_test, y_pred_lr_test)

print(f"   • R² Score: {lr_r2:.4f}")
print(f"   • MAE (Mean Absolute Error): {lr_mae:.4f}")
print(f"   • MSE (Mean Squared Error): {lr_mse:.4f}")
print(f"   • RMSE (Root Mean Squared Error): {lr_rmse:.4f}")
print(f"   • MAPE (Mean Absolute Percentage Error): {lr_mape:.2f}%")

print("\n5.3 validação cruzada (5-fold):")
cv_scores_lr = cross_val_score(lr_model, X_train_scaled, y_train, 
                                cv=5, scoring='r2')
print(f"   • R² médio: {cv_scores_lr.mean():.4f} (+/- {cv_scores_lr.std() * 2:.4f})")

print("\n5.4 top 10 features mais importantes (por coeficiente absoluto):")
feature_importance_lr = pd.DataFrame({
    'Feature': features,
    'Coefficient': np.abs(lr_model.coef_)
}).sort_values('Coefficient', ascending=False)

for idx, row in feature_importance_lr.head(10).iterrows():
    print(f"   {row['Feature'][:35]:.<35} {row['Coefficient']:.4f}")

print("\n\n6. modelo 2: árvore de decisão")
print("=" * 80)

print("\n6.1 treinamento com otimização de hiperparâmetros...")
print("   • realizando grid search...")

param_grid = {
    'max_depth': [5, 10, 15, 20, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2', None]
}

dt_base = DecisionTreeRegressor(random_state=42)
grid_search = GridSearchCV(
    dt_base, param_grid, cv=5, 
    scoring='r2', n_jobs=-1, verbose=0
)
grid_search.fit(X_train_scaled, y_train)

print(f"    grid search concluído!")
print(f"\n   melhores hiperparâmetros:")
for param, value in grid_search.best_params_.items():
    print(f"   • {param}: {value}")

dt_model = grid_search.best_estimator_
print("\n    modelo otimizado treinado com sucesso!")

y_pred_dt_train = dt_model.predict(X_train_scaled)
y_pred_dt_test = dt_model.predict(X_test_scaled)

print("\n6.2 métricas de desempenho:")
print("\n   conjunto de treino:")
print(f"   • R² Score: {r2_score(y_train, y_pred_dt_train):.4f}")
print(f"   • MAE (Mean Absolute Error): {mean_absolute_error(y_train, y_pred_dt_train):.4f}")
print(f"   • MSE (Mean Squared Error): {mean_squared_error(y_train, y_pred_dt_train):.4f}")
print(f"   • RMSE (Root Mean Squared Error): {np.sqrt(mean_squared_error(y_train, y_pred_dt_train)):.4f}")
print(f"   • MAPE (Mean Absolute Percentage Error): {mean_absolute_percentage_error(y_train, y_pred_dt_train):.2f}%")

print("\n   CONJUNTO DE TESTE:")
dt_r2 = r2_score(y_test, y_pred_dt_test)
dt_mae = mean_absolute_error(y_test, y_pred_dt_test)
dt_mse = mean_squared_error(y_test, y_pred_dt_test)
dt_rmse = np.sqrt(dt_mse)
dt_mape = mean_absolute_percentage_error(y_test, y_pred_dt_test)

print(f"   • R² Score: {dt_r2:.4f}")
print(f"   • MAE (Mean Absolute Error): {dt_mae:.4f}")
print(f"   • MSE (Mean Squared Error): {dt_mse:.4f}")
print(f"   • RMSE (Root Mean Squared Error): {dt_rmse:.4f}")
print(f"   • MAPE (Mean Absolute Percentage Error): {dt_mape:.2f}%")

print("\n6.3 validação cruzada (5-fold):")
cv_scores_dt = cross_val_score(dt_model, X_train_scaled, y_train, 
                                cv=5, scoring='r2')
print(f"   • R² médio: {cv_scores_dt.mean():.4f} (+/- {cv_scores_dt.std() * 2:.4f})")

print("\n6.4 top 10 features mais importantes:")
feature_importance_dt = pd.DataFrame({
    'Feature': features,
    'Importance': dt_model.feature_importances_
}).sort_values('Importance', ascending=False)

for idx, row in feature_importance_dt.head(10).iterrows():
    print(f"   {row['Feature'][:35]:.<35} {row['Importance']:.4f}")

print("\n\n7. comparação dos modelos")
print("=" * 80)

comparison = pd.DataFrame({
    'Métrica': ['R² Score', 'MAE', 'MSE', 'RMSE', 'MAPE (%)'],
    'Regressão Linear': [lr_r2, lr_mae, lr_mse, lr_rmse, lr_mape],
    'Árvore de Decisão': [dt_r2, dt_mae, dt_mse, dt_rmse, dt_mape]
})

print("\n7.1 tabela comparativa de métricas (conjunto de teste):")
print("-" * 80)
print(comparison.to_string(index=False))

print("\n7.2 análise comparativa:")
print("-" * 80)

if lr_r2 > dt_r2:
    print(f"   • Melhor R² Score: Regressão Linear ({lr_r2:.4f})")
    melhor_r2 = "Regressão Linear"
else:
    print(f"   • Melhor R² Score: Árvore de Decisão ({dt_r2:.4f})")
    melhor_r2 = "Árvore de Decisão"

if lr_mae < dt_mae:
    print(f"   • Menor MAE: Regressão Linear ({lr_mae:.4f})")
    melhor_mae = "Regressão Linear"
else:
    print(f"   • Menor MAE: Árvore de Decisão ({dt_mae:.4f})")
    melhor_mae = "Árvore de Decisão"

if lr_rmse < dt_rmse:
    print(f"   • Menor RMSE: Regressão Linear ({lr_rmse:.4f})")
    melhor_rmse = "Regressão Linear"
else:
    print(f"   • Menor RMSE: Árvore de Decisão ({dt_rmse:.4f})")
    melhor_rmse = "Árvore de Decisão"

if lr_mape < dt_mape:
    print(f"   • Menor MAPE: Regressão Linear ({lr_mape:.2f}%)")
    melhor_mape = "Regressão Linear"
else:
    print(f"   • Menor MAPE: Árvore de Decisão ({dt_mape:.2f}%)")
    melhor_mape = "Árvore de Decisão"

lr_wins = sum([melhor_r2 == "Regressão Linear", 
               melhor_mae == "Regressão Linear",
               melhor_rmse == "Regressão Linear",
               melhor_mape == "Regressão Linear"])
dt_wins = 4 - lr_wins

print(f"\n7.3 Resultado Final:")
print("-" * 80)
print(f"   • Regressão linear: {lr_wins}/4 métricas superiores")
print(f"   • Árvore de Decisão: {dt_wins}/4 métricas superiores")

if lr_wins > dt_wins:
    print(f"\n    modelo vencedor: regressão linear")
    print(f"      explica {lr_r2*100:.2f}% da variância nos dados de teste")
elif dt_wins > lr_wins:
    print(f"\n    modelo vencedor: árvore de decisão")
    print(f"      explica {dt_r2*100:.2f}% da variância nos dados de teste")
else:
    print(f"\n   empate: ambos os modelos têm desempenho similar")

print("\n\n8. gerando visualizações...")
print("-" * 80)

fig = plt.figure(figsize=(20, 12))

ax1 = plt.subplot(2, 3, 1)
metrics_plot = comparison.set_index('Métrica')[['Regressão Linear', 'Árvore de Decisão']]
metrics_plot.iloc[:4].plot(kind='bar', ax=ax1, width=0.8, color=['#3498db', '#e74c3c'])
ax1.set_title('comparação de métricas (menores = melhor, exceto r²)', fontsize=12, fontweight='bold')
ax1.set_ylabel('valor')
ax1.set_xlabel('métrica')
ax1.legend(title='modelo', loc='best')
ax1.grid(True, alpha=0.3)
plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')

ax2 = plt.subplot(2, 3, 2)
r2_data = pd.DataFrame({
    'Modelo': ['Regressão\nLinear', 'Árvore de\nDecisão'],
    'R² Score': [lr_r2, dt_r2]
})
bars = ax2.bar(r2_data['Modelo'], r2_data['R² Score'], color=['#3498db', '#e74c3c'], alpha=0.8)
ax2.set_title('R² Score - Conjunto de Teste', fontsize=12, fontweight='bold')
ax2.set_ylabel('R² Score')
ax2.set_ylim([0, 1])
ax2.grid(True, alpha=0.3, axis='y')
for bar in bars:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.4f}', ha='center', va='bottom', fontweight='bold')

ax3 = plt.subplot(2, 3, 3)
ax3.scatter(y_test, y_pred_lr_test, alpha=0.5, s=20, color='#3498db', edgecolors='navy', linewidth=0.5)
ax3.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='linha ideal')
ax3.set_xlabel('valores reais')
ax3.set_ylabel('valores preditos')
ax3.set_title(f'regressão linear: predições vs real\nR² = {lr_r2:.4f}', 
              fontsize=12, fontweight='bold')
ax3.legend()
ax3.grid(True, alpha=0.3)

ax4 = plt.subplot(2, 3, 4)
ax4.scatter(y_test, y_pred_dt_test, alpha=0.5, s=20, color='#e74c3c', edgecolors='darkred', linewidth=0.5)
ax4.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2, label='Linha Ideal')
ax4.set_xlabel('valores reais')
ax4.set_ylabel('valores preditos')
ax4.set_title(f'árvore de decisão: predições vs real\nR² = {dt_r2:.4f}', 
              fontsize=12, fontweight='bold')
ax4.legend()
ax4.grid(True, alpha=0.3)

ax5 = plt.subplot(2, 3, 5)
residuals_lr = y_test - y_pred_lr_test
ax5.hist(residuals_lr, bins=50, edgecolor='black', alpha=0.7, color='#3498db')
ax5.axvline(x=0, color='r', linestyle='--', linewidth=2, label='Zero')
ax5.set_xlabel('resíduos')
ax5.set_ylabel('frequência')
ax5.set_title('regressão linear: distribuição dos resíduos', 
              fontsize=12, fontweight='bold')
ax5.legend()
ax5.grid(True, alpha=0.3, axis='y')

ax6 = plt.subplot(2, 3, 6)
residuals_dt = y_test - y_pred_dt_test
ax6.hist(residuals_dt, bins=50, edgecolor='black', alpha=0.7, color='#e74c3c')
ax6.axvline(x=0, color='r', linestyle='--', linewidth=2, label='Zero')
ax6.set_xlabel('resíduos')
ax6.set_ylabel('frequência')
ax6.set_title('árvore de decisão: distribuição dos resíduos', 
              fontsize=12, fontweight='bold')
ax6.legend()
ax6.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
print("   gráfico 1: comparação de modelos")

fig2, ax = plt.subplots(figsize=(12, 8))
top_features = feature_importance_dt.head(15)
colors_gradient = plt.cm.Reds(np.linspace(0.4, 0.8, len(top_features)))
ax.barh(range(len(top_features)), top_features['Importance'], color=colors_gradient, edgecolor='black', linewidth=0.5)
ax.set_yticks(range(len(top_features)))
ax.set_yticklabels(top_features['Feature'])
ax.set_xlabel('importância', fontsize=12)
ax.set_title('top 15 features mais importantes - árvore de decisão', 
             fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3, axis='x')
ax.invert_yaxis()
plt.tight_layout()
print("   gráfico 2: feature importance")

fig3, (ax7, ax8) = plt.subplots(1, 2, figsize=(14, 6))

models = ['Regressão\nLinear', 'Árvore de\nDecisão']
mae_values = [lr_mae, dt_mae]
bars1 = ax7.bar(models, mae_values, color=['#3498db', '#e74c3c'], alpha=0.8, edgecolor='black', linewidth=1.5)
ax7.set_title('comparação de MAE (mean absolute error)', fontsize=14, fontweight='bold')
ax7.set_ylabel('MAE', fontsize=12)
ax7.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars1, mae_values):
    height = bar.get_height()
    ax7.text(bar.get_x() + bar.get_width()/2., height,
            f'{val:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=10)

rmse_values = [lr_rmse, dt_rmse]
bars2 = ax8.bar(models, rmse_values, color=['#3498db', '#e74c3c'], alpha=0.8, edgecolor='black', linewidth=1.5)
ax8.set_title('comparação de RMSE (root mean squared error)', fontsize=14, fontweight='bold')
ax8.set_ylabel('RMSE', fontsize=12)
ax8.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars2, rmse_values):
    height = bar.get_height()
    ax8.text(bar.get_x() + bar.get_width()/2., height,
            f'{val:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=10)

plt.tight_layout()
print("   gráfico 3: comparação de erros")

fig4, (ax9, ax10) = plt.subplots(1, 2, figsize=(14, 6))

ax9.hist(y, bins=50, color='#2ecc71', alpha=0.7, edgecolor='black', linewidth=0.5)
ax9.axvline(y.mean(), color='red', linestyle='--', linewidth=2, label=f'Média: {y.mean():.2f}')
ax9.axvline(y.median(), color='blue', linestyle='--', linewidth=2, label=f'Mediana: {y.median():.2f}')
ax9.set_xlabel('consumo Per Capita de Açúcar', fontsize=12)
ax9.set_ylabel('frequência', fontsize=12)
ax9.set_title('distribuição do consumo Per Capita de Açúcar', fontsize=14, fontweight='bold')
ax9.legend()
ax9.grid(True, alpha=0.3, axis='y')

ax10.boxplot(y, vert=True, patch_artist=True,
             boxprops=dict(facecolor='#2ecc71', alpha=0.7),
             medianprops=dict(color='red', linewidth=2),
             whiskerprops=dict(color='black', linewidth=1.5),
             capprops=dict(color='black', linewidth=1.5))
ax10.set_ylabel('consumo Per Capita de Açúcar', fontsize=12)
ax10.set_title('Boxplot: consumo Per Capita de Açúcar', fontsize=14, fontweight='bold')
ax10.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
print("   gráfico 4: distribuição da variável alvo")

fig5 = plt.figure(figsize=(10, 10))
ax11 = fig5.add_subplot(111, projection='polar')

metrics_names = ['R² Score', 'MAE\n(invertido)', 'RMSE\n(invertido)', 'MAPE\n(invertido)']
lr_values = [lr_r2, 1/(1+lr_mae), 1/(1+lr_rmse), 1/(1+lr_mape/100)]
dt_values = [dt_r2, 1/(1+dt_mae), 1/(1+dt_rmse), 1/(1+dt_mape/100)]

angles = np.linspace(0, 2 * np.pi, len(metrics_names), endpoint=False).tolist()
lr_values += lr_values[:1]
dt_values += dt_values[:1]
angles += angles[:1]

ax11.plot(angles, lr_values, 'o-', linewidth=2, label='Regressão Linear', color='#3498db')
ax11.fill(angles, lr_values, alpha=0.25, color='#3498db')
ax11.plot(angles, dt_values, 'o-', linewidth=2, label='Árvore de Decisão', color='#e74c3c')
ax11.fill(angles, dt_values, alpha=0.25, color='#e74c3c')

ax11.set_xticks(angles[:-1])
ax11.set_xticklabels(metrics_names, fontsize=11)
ax11.set_ylim(0, 1)
ax11.set_title('comparação de desempenho - gráfico radar\n(valores normalizados)', 
               fontsize=14, fontweight='bold', pad=20)
ax11.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
ax11.grid(True)

plt.tight_layout()
print("   gráfico 5: gráfico radar")

print("\n   exibindo todos os gráficos...")
plt.show()

print("\n\n9. CONCLUSÕES E INSIGHTS")
print("=" * 80)

print(f"""
RESUMO DA ANÁLISE:
-----------------
• Dataset: {df.shape[0]} amostras com {df.shape[1]} atributos
• Variável Alvo: {target}
• Modelos Comparados: Regressão Linear vs Árvore de Decisão

RESULTADOS:
-----------
1. Regressão Linear:
   - R² Score: {lr_r2:.4f} (explica {lr_r2*100:.2f}% da variância)
   - RMSE: {lr_rmse:.4f}
   - MAE: {lr_mae:.4f}
   - Validação Cruzada: {cv_scores_lr.mean():.4f} ± {cv_scores_lr.std()*2:.4f}

2. Árvore de Decisão (Otimizada):
   - R² Score: {dt_r2:.4f} (explica {dt_r2*100:.2f}% da variância)
   - RMSE: {dt_rmse:.4f}
   - MAE: {dt_mae:.4f}
   - Validação Cruzada: {cv_scores_dt.mean():.4f} ± {cv_scores_dt.std()*2:.4f}

INTERPRETAÇÃO:
--------------
• Os valores de R² indicam que ambos os modelos conseguem explicar
  uma porção significativa da variância no consumo de açúcar.
  
• A Árvore de Decisão foi otimizada com Grid Search para encontrar
  os melhores hiperparâmetros, melhorando sua generalização.
  
• A análise de resíduos mostra a qualidade das predições - resíduos
  centrados em zero indicam um modelo bem calibrado.

PRINCIPAIS FATORES INFLUENCIADORES:
-----------------------------------
""")

print("top 5 features mais importantes (arvore de Decisão):")
for i, (idx, row) in enumerate(feature_importance_dt.head(5).iterrows(), 1):
    print(f"   {i}. {row['Feature']}: {row['importance']:.4f}")

print("\n" + "="*80)
print("ANÁLISE CONCLUÍDA COM SUCESSO!")
print("="*80)
print("\nTodos os gráficos foram gerados com matplotlib!")
print("visualizações exibidas na tela")
print("\nobrigado por usar este sistema de análise")
