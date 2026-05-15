import warnings
import streamlit as st
import pickle
import pandas as pd

with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    model = pickle.load(open('titanic_model_s28145.pkl', 'rb'))

sex_d = {0: 'Kobieta', 1: 'Mężczyzna'}
pclass_d = {1: 'Pierwsza', 2: 'Druga', 3: 'Trzecia'}
embarked_d = {'C': 'Cherbourg (C)', 'Q': 'Queenstown (Q)', 'S': 'Southampton (S)'}


def prepare_features(pclass, age, sibsp, parch, fare, sex, embarked):
    return pd.DataFrame([{
        'Pclass': pclass,
        'Age': age,
        'SibSp': sibsp,
        'Parch': parch,
        'Fare': fare,
        'Sex_male': 1 if sex == 1 else 0,
        'Embarked_Q': 1 if embarked == 'Q' else 0,
        'Embarked_S': 1 if embarked == 'S' else 0,
    }])


def main():
    st.set_page_config(page_title='Czy przeżyłbyś katastrofę "Titanica"?')

    overview = st.container()
    left, right = st.columns(2)
    prediction = st.container()

    st.image('https://media1.popsugar-assets.com/files/thumbor/7CwCuGAKxTrQ4wPyOBpKjSsd1JI/fit-in/2048xorig/filters:format_auto-!!-:strip_icc-!!-/2017/04/19/743/n/41542884/5429b59c8e78fbc4_MCDTITA_FE014_H_1_.JPG')

    with overview:
        st.title('Czy przeżyłbyś katastrofę "Titanica"?')
        st.write('Podaj dane pasażera, aby sprawdzić szansę przeżycia katastrofy.')

    with left:
        pclass = st.radio(
            'Klasa kajuty',
            list(pclass_d.keys()),
            format_func=lambda x: pclass_d[x]
        )
        age = st.slider('Wiek', value=30, min_value=1, max_value=100)
        sibsp = st.slider('Liczba rodzeństwa / małżonków na pokładzie', value=0, min_value=0, max_value=8)
        parch = st.slider('Liczba rodziców / dzieci na pokładzie', value=0, min_value=0, max_value=6)

    with right:
        sex = st.radio(
            'Płeć',
            list(sex_d.keys()),
            format_func=lambda x: sex_d[x]
        )
        fare = st.slider('Cena biletu (£)', value=32, min_value=0, max_value=520)
        embarked = st.radio(
            'Port zaokrętowania',
            list(embarked_d.keys()),
            format_func=lambda x: embarked_d[x]
        )

    features = prepare_features(pclass, age, sibsp, parch, fare, sex, embarked)
    survival_prob = model.predict_proba(features)[0][1]
    survived = model.predict(features)[0]

    with prediction:
        st.markdown('---')
        st.header('Wynik predykcji')

        col1, col2 = st.columns(2)
        with col1:
            if survived == 1:
                st.success('Przeżyłbyś katastrofę')
            else:
                st.error('Nie przeżyłbyś katastrofy')
        with col2:
            st.metric(
                label='Prawdopodobieństwo przeżycia',
                value=f'{survival_prob * 100:.1f}%'
            )

        st.progress(float(survival_prob))
        st.caption(
            f'Dane: klasa {pclass_d[pclass]}, wiek {age}, '
            f'płeć {sex_d[sex]}, bilet £{fare}, '
            f'rodzeństwo/małżonkowie: {sibsp}, rodzice/dzieci: {parch}, '
            f'port: {embarked_d[embarked]}'
        )


if __name__ == '__main__':
    main()
