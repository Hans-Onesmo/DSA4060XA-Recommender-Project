"""Streamlit demo: Top-10 learning-resource recommendations from the three models.

Run from the repository root:   streamlit run app/app.py
It reads results/dashboard_data.json (created by the notebook), so no model is refitted.
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results' / 'dashboard_data.json'
LABEL = {'Popularity': 'Popularity baseline', 'ContentBased': 'Content-Based', 'TruncatedSVD': 'TruncatedSVD'}

st.set_page_config(page_title='Student Learning Resource Recommender', layout='wide')


@st.cache_data
def load():
    return json.loads(DATA.read_text())


if not DATA.exists():
    st.error('results/dashboard_data.json not found. Run the notebook first.')
    st.stop()

D = load()
items = D['items']
students = {s['id']: s for s in D['students']}
meta = D['meta']

st.title('Student Learning Resource Recommender')
st.caption('DSA 4060XA, option 44. ASSISTments 2009-10: %d students, %d assistments, %d interactions.' % (
    meta['students'], meta['assistments'], meta['interactions']))

tab_rec, tab_eval = st.tabs(['Recommendations', 'Model evaluation'])

with tab_rec:
    ids = sorted(students)
    sid = st.selectbox('Student ID', ids)
    model = st.radio('Model', D['models'], index=D['models'].index(meta['best_model']),
                     format_func=lambda m: LABEL[m], horizontal=True)
    s = students[sid]
    c1, c2, c3 = st.columns(3)
    c1.metric('Assistments practised', s['n'])
    c2.metric('Average first-attempt success', '%d%%' % round(s['a'] * 100))
    c3.metric('Class / teacher', '%s / %s' % (s['c'], s['t']))
    rec = pd.DataFrame([{'rank': i + 1, 'assistment': items[j][0], 'usual success': items[j][1], 'answer type': items[j][2]}
                        for i, j in enumerate(s['r'][D['models'].index(model)])])
    st.subheader('Top-10 recommended assistments')
    st.dataframe(rec.set_index('rank'), use_container_width=True)
    st.subheader('Recent practice (most recent first)')
    hist = pd.DataFrame([{'assistment': items[j][0], 'first-attempt success': c} for j, c in s['h']])
    st.dataframe(hist, use_container_width=True)
    st.caption('Recommendations are suggestions for a teacher to review, not decisions about a student.')

with tab_eval:
    k = st.radio('K', [5, 10], index=1, horizontal=True)
    m = pd.DataFrame([r for r in D['metrics'] if r['K'] == k]).set_index('model').drop(columns='K')
    st.dataframe(m.rename(index=LABEL).round(4), use_container_width=True)
    ci = pd.DataFrame(D['ci']).T.rename(index=LABEL).round(4)
    st.subheader('NDCG@10 with 95% bootstrap interval')
    st.dataframe(ci, use_container_width=True)
    st.subheader('By student history length')
    st.dataframe(pd.DataFrame(D['seg_history']).pivot(index='model', columns='group', values='ndcg').round(4))
    st.subheader('By school size')
    st.dataframe(pd.DataFrame(D['seg_school']).pivot(index='model', columns='group', values='ndcg').round(4))
