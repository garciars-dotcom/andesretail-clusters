import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

st.set_page_config(page_title="AndesRetail – Segmentación de clientes", page_icon="🛒", layout="wide")

# Variables numéricas que usa el K-means (mismo orden del entrenamiento)
NUM_COLS = ['Antiguedad_Meses', 'Recencia_Dias', 'Frecuencia_Compras', 'Gasto_Total_USD',
            'Articulos_Por_Orden', 'Descuento_Promedio_Pct', 'Puntaje_Satisfaccion']

NOMBRES = {
    'Antiguedad_Meses': 'Antigüedad (meses)',
    'Recencia_Dias': 'Recencia (días)',
    'Frecuencia_Compras': 'Frecuencia (compras)',
    'Gasto_Total_USD': 'Gasto total (USD)',
    'Articulos_Por_Orden': 'Artículos por orden',
    'Descuento_Promedio_Pct': 'Descuento promedio (%)',
    'Puntaje_Satisfaccion': 'Satisfacción (1–5)'
}

COLORES = {'Clientes VIP': '#2a9d8f',
           'Clientes en Riesgo': '#e76f51',
           'Clientes en Crecimiento': '#457b9d'}


# 1. Cargar datos, preprocesadores y modelo
@st.cache_resource
def cargar_modelos():
    imputer = joblib.load('imputer.joblib')
    scaler = joblib.load('scaler.joblib')
    kmeans = joblib.load('kmeans.joblib')
    return imputer, scaler, kmeans


@st.cache_data
def cargar_datos():
    clientes = pd.read_csv('clientes_segmentados.csv')
    perfiles = pd.read_csv('perfiles_clusters.csv')
    return clientes, perfiles


try:
    imputer, scaler, kmeans = cargar_modelos()
    clientes, perfiles = cargar_datos()
except Exception as e:
    st.error(f"Error al cargar los archivos: {e}")
    st.stop()

st.title("🛒 AndesRetail – Segmentación de clientes")
st.write("Explora los segmentos encontrados con K-means y clasifica nuevos clientes en tiempo real.")

tab1, tab2 = st.tabs(["📊 Exploración de clústeres", "🧾 Clasificar nuevo cliente"])

# 2. Exploración visual de los clústeres
with tab1:
    st.subheader("Gráfico de dispersión interactivo")

    tipo = st.radio("Tipo de gráfico", ["2D", "3D"], horizontal=True)
    c1, c2, c3 = st.columns(3)
    eje_x = c1.selectbox("Eje X", NUM_COLS, index=1, format_func=NOMBRES.get)
    eje_y = c2.selectbox("Eje Y", NUM_COLS, index=3, format_func=NOMBRES.get)
    eje_z = c3.selectbox("Eje Z", NUM_COLS, index=2, format_func=NOMBRES.get, disabled=(tipo == "2D"))

    datos_hover = ['CustomerID', 'Pais', 'Categoria_Favorita', 'Canal_Principal']
    if tipo == "2D":
        fig = px.scatter(clientes, x=eje_x, y=eje_y, color='Segmento',
                         color_discrete_map=COLORES, hover_data=datos_hover,
                         labels=NOMBRES, opacity=0.75)
    else:
        fig = px.scatter_3d(clientes, x=eje_x, y=eje_y, z=eje_z, color='Segmento',
                            color_discrete_map=COLORES, hover_data=datos_hover,
                            labels=NOMBRES, opacity=0.75)
        fig.update_traces(marker=dict(size=3))
    fig.update_layout(height=600, legend_title_text='Segmento')
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Perfiles de los segmentos")
    conteo = clientes['Segmento'].value_counts()
    for _, fila in perfiles.iterrows():
        n = int(conteo.get(fila['Segmento'], 0))
        with st.expander(f"{fila['Segmento']} – {n} clientes ({n / len(clientes) * 100:.1f} %)"):
            st.markdown(f"**Perfil:** {fila['Descripcion']}")
            st.markdown(f"**Oferta comercial:** {fila['Oferta']}")

# 3. Clasificación de nuevos clientes
with tab2:
    st.subheader("Datos del nuevo cliente")

    with st.form("form_cliente"):
        c1, c2, c3 = st.columns(3)
        pais = c1.selectbox("País", ['Colombia', 'México', 'Chile', 'Perú', 'Argentina'])
        categoria = c2.selectbox("Categoría favorita", ['Tecnología', 'Hogar y Decoración',
                                                        'Moda y Accesorios', 'Deportes', 'Salud y Belleza'])
        canal = c3.selectbox("Canal principal", ['App Móvil', 'Web Desktop', 'Social Commerce'])

        c1, c2 = st.columns(2)
        antiguedad = c1.number_input("Antigüedad (meses)", min_value=1, max_value=120, value=12, step=1)
        recencia = c2.number_input("Recencia (días desde la última compra)", min_value=0, max_value=3600, value=30, step=1)
        frecuencia = c1.number_input("Frecuencia (número de pedidos)", min_value=1, max_value=100, value=6, step=1)
        gasto = c2.number_input("Gasto total (USD)", min_value=0.01, max_value=10000.0, value=500.0, step=10.0)
        articulos = c1.number_input("Artículos por orden (promedio)", min_value=1.0, max_value=20.0, value=2.5, step=0.1)
        descuento = c2.number_input("Descuento promedio (%)", min_value=0.0, max_value=100.0, value=12.0, step=0.5)
        satisfaccion = st.slider("Puntaje de satisfacción", min_value=1.0, max_value=5.0, value=4.0, step=0.1)

        enviar = st.form_submit_button("Clasificar cliente")

    if enviar:
        # Regla de calidad: la última compra no puede ser anterior al registro
        if recencia > antiguedad * 30:
            st.error(f"La recencia ({recencia} días) no puede superar la antigüedad del cliente "
                     f"({antiguedad} meses ≈ {antiguedad * 30} días).")
            st.stop()

        nuevo = pd.DataFrame([[antiguedad, recencia, frecuencia, gasto,
                               articulos, descuento, satisfaccion]], columns=NUM_COLS)

        # Mismas transformaciones del entrenamiento: imputer -> scaler -> K-means
        nuevo_imp = pd.DataFrame(imputer.transform(nuevo), columns=NUM_COLS)
        nuevo_esc = pd.DataFrame(scaler.transform(nuevo_imp), columns=NUM_COLS)
        cluster = int(kmeans.predict(nuevo_esc)[0])

        perfil = perfiles[perfiles['Cluster'] == cluster].iloc[0]

        st.markdown("---")
        st.success(f"### Segmento asignado: {perfil['Segmento']}")
        st.markdown(f"**Perfil:** {perfil['Descripcion']}")
        st.info(f"**Oferta comercial recomendada:** {perfil['Oferta']}")
        st.caption(f"Cliente de {pais} · Categoría favorita: {categoria} · Canal: {canal}")

        # Ubicar al nuevo cliente frente a la base
        fig_n = px.scatter(clientes, x='Recencia_Dias', y='Gasto_Total_USD', color='Segmento',
                           color_discrete_map=COLORES, labels=NOMBRES, opacity=0.4)
        fig_n.add_scatter(x=[recencia], y=[gasto], mode='markers', name='Nuevo cliente',
                          marker=dict(color='black', size=16, symbol='star'))
        fig_n.update_layout(height=450, title='Ubicación del nuevo cliente (Recencia vs Gasto)')
        st.plotly_chart(fig_n, use_container_width=True)
