import streamlit as st
import pandas as pd
import numpy as np
import pickle
import subprocess
import time
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(
    page_title="Дискілердің істен шығуын бақылау",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .main { padding: 20px; }
    .metric-card { padding: 20px; border-radius: 10px; margin: 10px 0; }
    .status-green { background-color: #d4edda; border-left: 5px solid #28a745; }
    .status-yellow { background-color: #fff3cd; border-left: 5px solid #ffc107; }
    .status-red { background-color: #f8d7da; border-left: 5px solid #dc3545; }
    </style>
    """, unsafe_allow_html=True)


@st.cache_resource
def load_model():
    try:
        with open('random_forest_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('feature_names.pkl', 'rb') as f:
            feature_names = pickle.load(f)
        return model, feature_names
    except FileNotFoundError:
        st.error("Модель файлдары табылмады!")
        st.stop()


class SmartctlReader:
    @staticmethod
    def get_disks():
        try:
            result = subprocess.run(['smartctl', '--scan'], capture_output=True, text=True, timeout=10)
            disks = []
            for line in result.stdout.split('\n'):
                if line.strip() and not line.startswith('#'):
                    parts = line.split()
                    if parts:
                        disks.append(parts[0])
            return disks
        except Exception as e:
            st.warning(f"Дискілер тізімін алу кезінде қате шықты: {e}")
            return []

    @staticmethod
    def get_smart_data(disk_name):
        try:
            result = subprocess.run(['smartctl', '-a', disk_name], capture_output=True, text=True, timeout=10)
            if result.returncode != 0 and ('denied' in result.stderr.lower()):
                try:
                    result = subprocess.run(['sudo', 'smartctl', '-a', disk_name], capture_output=True, text=True,
                                            timeout=10)
                except Exception:
                    pass

            if result.stdout:
                return SmartctlReader.parse_smart_output(result.stdout)
            else:
                st.warning(f"{disk_name} дискісінен деректер алу мүмкін болмады")
                return None
        except Exception as e:
            st.warning(f"{disk_name} оқу кезінде қате шықты: {e}")
            return None

    @staticmethod
    def parse_smart_output(output):
        data = {
            'smart_1_raw': 0, 'smart_5_raw': 0, 'smart_187_raw': 0,
            'smart_194_raw': 0, 'smart_197_raw': 0, 'smart_198_raw': 0, 'smart_199_raw': 0,
        }
        smart_mapping = {
            '1': 'smart_1_raw', '5': 'smart_5_raw', '187': 'smart_187_raw',
            '194': 'smart_194_raw', '197': 'smart_197_raw', '198': 'smart_198_raw', '199': 'smart_199_raw'
        }
        for line in output.split('\n'):
            for smart_id, key in smart_mapping.items():
                if line.strip().startswith(smart_id + ' '):
                    parts = line.split()
                    if len(parts) >= 10:
                        try:
                            data[key] = int(parts[9])
                        except (ValueError, IndexError):
                            pass
        return data


def main():
    model, feature_names = load_model()

    st.title("Қатты дискілердің істен шығуын бақылау")
    st.markdown("SMART деректері және Machine Learning арқылы дискілердің істен шығуын болжау")

    with st.sidebar:
        st.header("Параметрлер")

        st.subheader("1. Дискіні таңдау")
        disks = SmartctlReader.get_disks()

        if not disks:
            st.warning("Дискілер табылмады. Мысал деректерін қолданыңыз.")
            disk_choice = "demo"
            use_demo = True
        else:
            disk_choice = st.selectbox("Дискіні таңдаңыз:", disks, help="Бақылау үшін дискіні таңдаңыз")
            use_demo = st.checkbox("Нақты деректердің орнына мысал деректерін қолдану", value=False)

        st.subheader("2. Дабыл шектері")
        threshold_yellow = st.slider("YELLOW (Сары) шегі", 0.0, 1.0, 0.3,
                                     help="Ықтималдық осыдан жоғары болса → YELLOW")
        threshold_red = st.slider("RED (Қызыл) шегі", 0.0, 1.0, 0.7, help="Ықтималдық осыдан жоғары болса → RED")

        st.subheader("3. Жаңарту")
        auto_refresh = st.checkbox("Әр 30 секунд сайын автоматты түрде жаңарту", value=False)
        if st.button("Қазір жаңарту"):
            st.rerun()

        if auto_refresh:
            time.sleep(30)
            st.rerun()

    if use_demo:
        st.info("Демо деректер қолданылуда")
        smart_data = {
            'smart_1_raw': 150, 'smart_5_raw': 15, 'smart_187_raw': 2,
            'smart_194_raw': 50, 'smart_197_raw': 3, 'smart_198_raw': 1, 'smart_199_raw': 0,
        }
    else:
        st.info(f"Дискіден деректер алынуда: {disk_choice}")
        with st.spinner("SMART деректерін оқу..."):
            smart_data = SmartctlReader.get_smart_data(disk_choice)

        if smart_data is None:
            st.error("SMART деректерін алу мүмкін болмады")
            return

    X = np.array([[smart_data.get(f, 0) for f in feature_names]])
    probability = model.predict_proba(X)[0][1]

    if probability > threshold_red:
        status = "RED (Қауіпті)"
        status_color = "red"
        recommendation = "ШҰҒЫЛ: Дискіні бір сағат ішінде ауыстырыңыз!"
        rec_status = "Шұғыл"
    elif probability > threshold_yellow:
        status = "YELLOW (Ескерту)"
        status_color = "orange"
        recommendation = "Бір апта ішінде ауыстыруға дайындалу қажет"
        rec_status = "Назар аударыңыз"
    else:
        status = "GREEN (Қалыпты)"
        status_color = "green"
        recommendation = "Диск қалыпты, әдеттегідей бақылаңыз"
        rec_status = "Қалыпты"

    st.subheader("Талдау нәтижелері")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(label="Диск мәртебесі", value=status, help="Модель болжамы негізіндегі мәртебе")
    with col2:
        st.metric(label="Істен шығу ықтималдығы", value=f"{probability * 100:.1f}%",
                  help="Бір апта ішінде істен шығу ықтималдығы")
    with col3:
        st.metric(label="Ахуал", value=rec_status, help=recommendation)

    st.markdown(f"### Ұсыныс:\n**{recommendation}**")

    st.subheader("SMART метрикалары")
    col1, col2 = st.columns(2)

    with col1:
        st.write("**Негізгі көрсеткіштер:**")
        metrics_table = pd.DataFrame({
            'Метрика': [
                'Reallocated Sectors (smart_5)',
                'Current Pending (smart_197)',
                'Uncorrectable (smart_198)',
                'Temperature (smart_194)',
                'Read Errors (smart_1)',
            ],
            'Мән': [
                smart_data['smart_5_raw'],
                smart_data['smart_197_raw'],
                smart_data['smart_198_raw'],
                smart_data['smart_194_raw'],
                smart_data['smart_1_raw'],
            ],
            'Мәртебе': [
                'Критикалық' if smart_data['smart_5_raw'] > 20 else 'Ескерту' if smart_data[
                                                                                     'smart_5_raw'] > 5 else 'Қалыпты',
                'Критикалық' if smart_data['smart_197_raw'] > 10 else 'Ескерту' if smart_data[
                                                                                       'smart_197_raw'] > 0 else 'Қалыпты',
                'Критикалық' if smart_data['smart_198_raw'] > 5 else 'Ескерту' if smart_data[
                                                                                      'smart_198_raw'] > 0 else 'Қалыпты',
                'Критикалық' if smart_data['smart_194_raw'] > 55 else 'Ескерту' if smart_data[
                                                                                       'smart_194_raw'] > 45 else 'Қалыпты',
                'Ескерту' if smart_data['smart_1_raw'] > 200 else 'Қалыпты',
            ]
        })
        st.dataframe(metrics_table, use_container_width=True, hide_index=True)

    with col2:
        fig = go.Figure()
        fig.add_hline(y=threshold_yellow, line_dash="dash", line_color="orange", annotation_text="YELLOW",
                      annotation_position="right")
        fig.add_hline(y=threshold_red, line_dash="dash", line_color="red", annotation_text="RED",
                      annotation_position="right")
        fig.add_bar(x=['Істен шығу ықтималдығы'], y=[probability], marker_color=status_color,
                    text=[f'{probability * 100:.1f}%'], textposition='outside')
        fig.update_layout(title="Істен шығу ықтималдығы", yaxis_title="Ықтималдық", xaxis_title="", height=300,
                          showlegend=False, yaxis_range=[0, 1])
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Болжам үшін белгілердің маңыздылығы")
    importance_data = pd.DataFrame({
        'Белгі': [
            'smart_5 (Reallocated)', 'smart_197 (Pending)', 'smart_198 (Uncorrectable)',
            'smart_187 (Reported Uncorr)', 'smart_194 (Temperature)', 'smart_1 (Read Errors)', 'smart_199 (CRC Errors)'
        ],
        'Маңыздылығы (%)': [33.5, 28.7, 17.6, 11.3, 7.0, 2.0, 0.0]
    })
    fig2 = px.bar(importance_data, x='Маңыздылығы (%)', y='Белгі', orientation='h', color='Маңыздылығы (%)',
                  color_continuous_scale='RdYlGn_r', title="Модельдегі белгілердің маңыздылығы")
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Мәртебелер үшін шекті мәндер")
    thresholds_table = pd.DataFrame({
        'Мәртебе': ['GREEN', 'YELLOW', 'RED'],
        'Ықтималдық ауқымы': [
            f'0% - {threshold_yellow * 100:.0f}%',
            f'{threshold_yellow * 100:.0f}% - {threshold_red * 100:.0f}%',
            f'{threshold_red * 100:.0f}% - 100%'
        ],
        'Әрекет': [
            'Әдеттегідей бақылау',
            'Бір апта ішінде ауыстыруға дайындалу',
            'Бір сағат ішінде ауыстыру'
        ]
    })
    st.dataframe(thresholds_table, use_container_width=True, hide_index=True)

    with st.expander("Модель туралы ақпарат"):
        st.write('''
        **Машиналық оқыту моделі: Random Forest**
        - **Оқытылды:** Backblaze нақты деректерінде (10,000+ диск)
        - **Белгілер:** 7 SMART атрибуты
        - **Тест сапасы:** Recall 100%, Precision 100%, F1 1.0
        - **Нақты деректерде:** 95-99% Recall күтіледі

        **Ең маңызды белгілер:**
        1. smart_5 (Reallocated Sectors) - 33.5%
        2. smart_197 (Current Pending Sectors) - 28.7%
        3. smart_198 (Offline Uncorrectable) - 17.6%

        **Қолданылатын SMART атрибуттары:**
        - smart_1: Raw Read Error Rate
        - smart_5: Reallocated Sectors Count
        - smart_187: Reported Uncorrectable Errors
        - smart_194: Temperature
        - smart_197: Current Pending Sector Count
        - smart_198: Offline Uncorrectable Sector Count
        - smart_199: UltraDMA CRC Error Count
        ''')

    st.markdown("---")
    st.markdown(
        f"<div style='text-align: center; color: gray; font-size: 12px;'>Disk Failure Monitor v1.0 | Соңғы жаңарту: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>",
        unsafe_allow_html=True)


if __name__ == '__main__':
    main()