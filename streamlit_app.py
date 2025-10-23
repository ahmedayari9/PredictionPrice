import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from sklearn.tree import export_text

# Configuration de la page
st.set_page_config(
    page_title="💰 Prédiction Prix Restaurants",
    page_icon="💰",
    layout="wide"
)

# Titre principal
st.title("💰 Prédiction des Prix de Restaurants")
st.markdown("### Modèle d'Arbre de Décision pour prédire le niveau de prix")
st.markdown("---")

@st.cache_data
def load_and_prepare_data():
    """Charge et prépare les données depuis le fichier CSV"""
    try:
        # Charger les données
        restaurants = pd.read_csv('restaurants.csv', sep=';')
        restaurants.columns = restaurants.columns.str.strip()
        
        # Nettoyage de base
        restaurants = restaurants.dropna(subset=['Price_Num'])
        
        # Sélectionner et préparer les caractéristiques
        features = restaurants[['Alcohol_Service', 'Smoking_Allowed', 'Franchise', 'Parking', 'Area', 'City']].copy()
        target = restaurants['Price']
        
        # Encoder les variables catégorielles
        label_encoders = {}
        categorical_columns = ['Alcohol_Service', 'Smoking_Allowed', 'Franchise', 'Parking', 'Area', 'City']
        
        for col in categorical_columns:
            le = LabelEncoder()
            features[col] = le.fit_transform(features[col].astype(str))
            label_encoders[col] = le
        
        # Encoder la variable cible (Price)
        price_encoder = LabelEncoder()
        target_encoded = price_encoder.fit_transform(target)
        
        return restaurants, features, target_encoded, label_encoders, price_encoder, target
        
    except Exception as e:
        st.error(f"❌ Erreur lors du chargement du fichier 'restaurants.csv': {e}")
        st.info("💡 Assurez-vous que le fichier 'restaurants.csv' est dans le même répertoire que streamlit_app.py")
        return None, None, None, None, None, None

@st.cache_data
def train_model(features, target_encoded):
    """Entraîne le modèle d'arbre de décision"""
    # Diviser les données
    X_train, X_test, y_train, y_test = train_test_split(
        features, target_encoded, test_size=0.2, random_state=42
    )
    
    # Créer et entraîner l'arbre de décision
    model = DecisionTreeClassifier(
        max_depth=4,
        min_samples_split=3,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    
    # Évaluer le modèle
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    
    return model, X_train, X_test, y_train, y_test, accuracy, predictions

def predict_price(model, restaurant_features, label_encoders, price_encoder):
    """Prédit le prix pour un nouveau restaurant"""
    encoded_features = []
    for col, le in label_encoders.items():
        if col in restaurant_features:
            try:
                encoded_val = le.transform([restaurant_features[col]])[0]
                encoded_features.append(encoded_val)
            except ValueError:
                encoded_features.append(0)
    
    prediction_encoded = model.predict([encoded_features])[0]
    predicted_price = price_encoder.inverse_transform([prediction_encoded])[0]
    
    return predicted_price

# Chargement des données
restaurants, features, target_encoded, label_encoders, price_encoder, target = load_and_prepare_data()

if restaurants is not None:
    
    # Entraînement du modèle
    model, X_train, X_test, y_train, y_test, accuracy, predictions = train_model(features, target_encoded)
    
    # Layout principal
    tab1, tab2, tab3, tab4 = st.tabs(["🎯 Prédiction", "📊 Performance", "🌳 Visualisation", "📈 Données"])
    
    with tab1:
        st.header("🎯 Prédire le Prix d'un Restaurant")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("📝 Caractéristiques du Restaurant")
            
            # Obtenir les valeurs uniques pour chaque caractéristique
            alcohol_options = restaurants['Alcohol_Service'].unique()
            smoking_options = restaurants['Smoking_Allowed'].unique()
            franchise_options = restaurants['Franchise'].unique()
            parking_options = restaurants['Parking'].unique()
            area_options = restaurants['Area'].unique()
            city_options = restaurants['City'].unique()
            
            # Interface de saisie
            alcohol_service = st.selectbox("🍷 Service d'alcool", alcohol_options)
            smoking_allowed = st.selectbox("🚬 Autorisation de fumer", smoking_options)
            franchise = st.selectbox("🏢 Franchise", franchise_options)
            parking = st.selectbox("🚗 Parking", parking_options)
            area = st.selectbox("🏘️ Zone", area_options)
            city = st.selectbox("🏙️ Ville", city_options)
            
            # Bouton de prédiction
            if st.button("💰 Prédire le Prix", type="primary", use_container_width=True):
                new_restaurant = {
                    'Alcohol_Service': alcohol_service,
                    'Smoking_Allowed': smoking_allowed,
                    'Franchise': franchise,
                    'Parking': parking,
                    'Area': area,
                    'City': city
                }
                
                predicted_price = predict_price(model, new_restaurant, label_encoders, price_encoder)
                
                # Affichage du résultat
                st.success(f"🎉 **Prix prédit : {predicted_price}**")
                
                # Statistiques du prix prédit
                same_price_count = len(restaurants[restaurants['Price'] == predicted_price])
                total_restaurants = len(restaurants)
                percentage = (same_price_count / total_restaurants) * 100
                
                st.info(f"📊 {same_price_count} restaurants ({percentage:.1f}%) ont ce niveau de prix dans notre base de données")
        
        with col2:
            st.subheader("📊 Informations du Modèle")
            
            # Métriques du modèle
            st.metric("🎯 Précision du modèle", f"{accuracy:.2%}")
            st.metric("🔢 Nombre de restaurants", len(restaurants))
            st.metric("📊 Données d'entraînement", len(X_train))
            st.metric("🧪 Données de test", len(X_test))
            
            # Distribution des prix
            st.subheader("📈 Distribution des Prix")
            price_counts = restaurants['Price'].value_counts()
            
            fig_pie = px.pie(
                values=price_counts.values, 
                names=price_counts.index,
                title="Répartition des Niveaux de Prix"
            )
            st.plotly_chart(fig_pie, use_container_width=True)
    
    with tab2:
        st.header("📊 Performance du Modèle")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("🎯 Métriques de Performance")
            st.metric("Précision (Accuracy)", f"{accuracy:.2%}")
            
            # Rapport de classification
            report = classification_report(y_test, predictions, target_names=price_encoder.classes_, output_dict=True)
            
            # Convertir en DataFrame pour un meilleur affichage
            report_df = pd.DataFrame(report).transpose()
            report_df = report_df.round(3)
            
            st.subheader("📋 Rapport de Classification")
            st.dataframe(report_df, use_container_width=True)
        
        with col2:
            st.subheader("🔍 Importance des Caractéristiques")
            
            # Importance des caractéristiques
            feature_importance = pd.DataFrame({
                'Caractéristique': features.columns,
                'Importance': model.feature_importances_
            }).sort_values('Importance', ascending=False)
            
            fig_bar = px.bar(
                feature_importance, 
                x='Importance', 
                y='Caractéristique',
                orientation='h',
                title="Importance des Caractéristiques dans le Modèle"
            )
            st.plotly_chart(fig_bar, use_container_width=True)
            
            st.dataframe(feature_importance, use_container_width=True)
    
    with tab3:
        st.header("🌳 Visualisation de l'Arbre de Décision")
        
        # Affichage de l'arbre de décision
        fig, ax = plt.subplots(figsize=(20, 10))
        plot_tree(model,
                 feature_names=features.columns,
                 class_names=price_encoder.classes_,
                 filled=True,
                 rounded=True,
                 fontsize=8)
        plt.title("Arbre de Décision pour la Prédiction des Prix", fontsize=16)
        st.pyplot(fig)
        
        # Règles de l'arbre en format texte
        st.subheader("📜 Règles de Décision")
        tree_rules = export_text(model, feature_names=list(features.columns))
        st.text(tree_rules)
    
    with tab4:
        st.header("📈 Exploration des Données")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("📊 Statistiques Générales")
            st.dataframe(restaurants.describe(include='all'), use_container_width=True)
            
            # Distribution par ville
            st.subheader("🏙️ Restaurants par Ville")
            city_counts = restaurants['City'].value_counts().head(10)
            fig_city = px.bar(x=city_counts.values, y=city_counts.index, orientation='h',
                             title="Top 10 des Villes avec le Plus de Restaurants")
            st.plotly_chart(fig_city, use_container_width=True)
        
        with col2:
            st.subheader("🔍 Filtrage des Données")
            
            # Filtres
            selected_city = st.selectbox("Filtrer par ville", ['Toutes'] + list(restaurants['City'].unique()))
            selected_price = st.selectbox("Filtrer par prix", ['Tous'] + list(restaurants['Price'].unique()))
            
            # Appliquer les filtres
            filtered_data = restaurants.copy()
            if selected_city != 'Toutes':
                filtered_data = filtered_data[filtered_data['City'] == selected_city]
            if selected_price != 'Tous':
                filtered_data = filtered_data[filtered_data['Price'] == selected_price]
            
            st.subheader(f"📋 Données Filtrées ({len(filtered_data)} restaurants)")
            st.dataframe(filtered_data.head(10), use_container_width=True)
            
            # Téléchargement des données filtrées
            csv = filtered_data.to_csv(index=False)
            st.download_button(
                label="📥 Télécharger les données filtrées",
                data=csv,
                file_name='restaurants_filtered.csv',
                mime='text/csv'
            )

else:
    st.stop()

# Footer
st.markdown("---")
st.markdown("💰 **Application de Prédiction de Prix** - Modèle d'Arbre de Décision")