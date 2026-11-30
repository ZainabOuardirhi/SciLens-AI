"""SciLens AI: local research interface and recorded pilot replay."""
import json, os, re
from pathlib import Path
import pandas as pd
import streamlit as st

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('SCILENS_ROOT', HERE)).expanduser().resolve()
MODES={'Scoped text RAG':'scoped_text','Scoped multimodal RAG':'scoped_multimodal','Agentic RAG · model-checked':'scoped_agentic'}
QUESTIONS=json.loads((HERE/'evaluation/questions.json').read_text())
PILOT=json.loads((HERE/'evaluation/pilot_replay.json').read_text())
PAPERS={
'PMC9177850':'Prostate cancer therapy personalization via multi-modal deep learning',
'PMC9643479':'PD-L1 prediction from breast cancer histopathology',
'PMC10858881':'Regression-based molecular biomarker prediction',
'PMC11582649':'In-context learning for multimodal pathology classification',
'PMC10796367':'Histopathology-based SCLC prognosis and therapeutic response'}
NOTES={'Q01':'All four requested facts recovered by both scoped multimodal and agentic RAG; this does not isolate the verifier contribution.', 'Q04':'Known failure case: the evaluated configurations repeated the question rather than answering it. The live app adds a declarative-claim validator; its effect has not been benchmarked.', 'Q06':'All three requested recurrence pairs were recovered, but the response also mislabels non-recurrence values as recurrence. Do not use as clinical evidence.', 'Q09':'Source restriction avoids the unsupported assertion that 0.03 is displayed in Figure 1. Generic abstention is less informative than a precise absence statement.', 'Q10':'The table does not list individual patient names. The agentic response abstains.'}
st.set_page_config(page_title='SciLens AI',page_icon='🔬',layout='wide')
st.markdown('''<style>
.block-container{max-width:1320px;padding-top:2rem;padding-bottom:3rem} [data-testid="stMetric"]{border:1px solid #dce4ed;border-radius:12px;padding:14px} .hero{padding:24px 28px;background:#122b43;color:#fff;border-radius:14px;margin-bottom:20px} .hero h1{margin:0;font-size:2.4rem;letter-spacing:-.03em;color:#fff} .hero p{margin:5px 0 0;color:#cfdfed} .eyebrow{font-size:.75rem;letter-spacing:.16em;color:#86d9d1;font-weight:700}
</style><div class="hero"><div class="eyebrow">SCIENTIFIC EVIDENCE INTELLIGENCE</div><h1>SciLens AI</h1><p>Multimodal literature analysis · source-constrained RAG · claim-level verification</p></div>''',unsafe_allow_html=True)
with st.sidebar:
    st.header('Workspace')
    page=st.radio('Navigate',['Research assistant','Scientific library','Evaluation','About'],label_visibility='collapsed')
    live=st.radio('Execution',['Recorded pilot replay','Live local GPU inference'])=='Live local GPU inference'
    st.caption('Live mode uses your local cached models. Replay mode requires no GPU or downloads.')
    st.divider(); st.caption('Research prototype • Not for clinical decision-making.')

@st.cache_resource(show_spinner=False)
def backend():
    import engine
    engine.initialize()
    return engine

@st.cache_data
def library():
    path=ROOT/'outputs/chunks/scientific_chunks.json'
    return json.loads(path.read_text()) if path.exists() else []

def locate_image(record):
    if not record.get('image_path'): return None
    file=ROOT/'data/reference_figures'/record['paper_id']/Path(record['image_path']).name
    return file if file.is_file() else None

def evidence_view(records):
    if not records:
        st.caption('No live evidence payload in this view. Recorded source identifiers refer to the original experiment.')
    for r in records:
        title=f"[{r.get('citation_id', '—')}] {r.get('label') or 'Scientific passage'} · {r['paper_id']} · {r['modality']}"
        with st.expander(title):
            st.markdown(f"[Open publication](https://europepmc.org/articles/{r['paper_id']})")
            image=locate_image(r)
            if image: st.image(str(image),caption=r.get('label'))
            if r.get('rows'):
                st.dataframe(pd.DataFrame(r['rows']),hide_index=True,use_container_width=True)
            st.text(r.get('text',''))

if page=='Research assistant':
    a,b,c,d=st.columns(4); a.metric('Pilot publications',5); b.metric('Scientific figures',23); c.metric('Tables',10); d.metric('Sections',85)
    st.subheader('Research question')
    examples=[q for q in QUESTIONS if q['id'] in PILOT]
    chosen=st.selectbox('Example', ['Custom question']+[q['id']+' · '+q['category'] for q in examples],index=1)
    sample=next((q for q in examples if chosen.startswith(q['id']+' ·')),None)
    mode=MODES[st.selectbox('Reasoning configuration',list(MODES),index=2)]
    if live:
        question=st.text_area('Question',sample['question'] if sample else '',key='question_'+chosen,height=110)
        options=['All publications']+list(PAPERS)
        selected=st.selectbox('Source publication',options,index=options.index(sample['paper_id']) if sample else 0,format_func=lambda x:x if x=='All publications' else f'{x} · {PAPERS[x]}')
        if st.button('Analyze scientific evidence',type='primary',disabled=not question.strip()):
            st.session_state.pop('result',None)
            try:
                with st.spinner('Retrieving evidence and running local reasoning…'):
                    st.session_state.result=backend().ask(question.strip(),None if selected=='All publications' else selected,mode)
            except Exception as exc:
                st.error(f'Live inference failed: {exc}')
        result=st.session_state.get('result')
        if result:
            st.caption(f"Last completed run · {result['mode']} · {result['question']}")
            if result.get('paper_id'): st.caption('Source: '+result['paper_id'])
            x,y,z=st.columns(3); x.metric('Latency',f"{result['latency_seconds']:.2f} s"); y.metric('Evidence items',len(result['evidence'])); z.metric('Image inputs',result.get('n_images',0))
            ans,ev,ver=st.tabs(['Scientific answer','Evidence sources','Claim verification'])
            with ans:
                st.markdown(result['answer'] or 'No factual claims returned.')
                st.download_button('Export answer',result['answer'],file_name='scilens_answer.md')
                st.download_button('Export complete run',json.dumps(result,ensure_ascii=False,indent=2,default=str),file_name='scilens_result.json',mime='application/json')
            with ev: evidence_view(result['evidence'])
            with ver:
                st.warning('Model-assessed support is not independent scientific validation.')
                if result.get('verification'): st.dataframe(pd.DataFrame(result['verification']),hide_index=True,use_container_width=True)
                else: st.info('No verification results for this configuration.')
    else:
        if not sample: st.info('Choose a recorded question or enable live inference for custom questions.')
        else:
            st.info('Recorded output from the pilot evaluation. No new inference is performed.')
            st.write(sample['question']); st.markdown(f"[Source publication · {sample['paper_id']}](https://europepmc.org/articles/{sample['paper_id']})")
            answer=PILOT[sample['id']][mode]
            st.subheader('Recorded answer'); st.markdown(answer)
            st.subheader('Scientific assessment'); st.write(NOTES[sample['id']]); st.write('**Reference facts**'); st.write('\n'.join('- '+x for x in sample['reference_facts']))
            st.download_button('Export recorded answer',answer,file_name=f"{sample['id']}_{mode}.md")
            st.caption('Replay shows the recorded experimental results; the small live-app validation changes are not included in these measurements.')
elif page=='Scientific library':
    st.subheader('Biomedical publication library')
    query=st.text_input('Filter publications')
    records=library()
    for pid,title in PAPERS.items():
        if query.lower() not in (pid+' '+title).lower(): continue
        with st.expander(title+' · '+pid):
            st.markdown(f'[View original publication](https://europepmc.org/articles/{pid})')
            pdf=ROOT/'data/papers'/f'{pid}.pdf'
            if pdf.exists(): st.download_button('Open local PDF',pdf.read_bytes(),file_name=pdf.name,mime='application/pdf',key=pid)
            items=[r for r in records if r['paper_id']==pid and r['modality'] in {'figure','table'}]
            if items:
                # select a single item, avoiding nested expanders
                labels=[f"{r['label']} · {r['modality']}" for r in items]
                idx=st.selectbox('Browse scientific evidence',range(len(items)),format_func=lambda i:labels[i],key=pid+'_item')
                r=items[idx]; im=locate_image(r)
                if im: st.image(str(im),caption=r['label'])
                if r.get('rows'): st.dataframe(pd.DataFrame([row+['']*(max(map(len,r['rows']))-len(row)) for row in r['rows']]),hide_index=True)
                st.text(r['text'])
            else: st.caption('Publisher assets are not installed in this workspace. Use prepare_corpus.py to restore them.')
elif page=='Evaluation':
    st.subheader('Pilot evaluation · recorded measurements')
    st.caption('Small development benchmark; not a held-out evaluation or overall scientific accuracy.')
    a,b,c=st.columns(3); a.metric('Hybrid publication Hit@5','90%'); b.metric('Q01 visual fact recall','100%','+25 percentage points'); c.metric('Pilot completion','15/15')
    st.markdown('#### Publication retrieval · 10 questions')
    df=pd.DataFrame({'BM25':[.8,.8,.6,.8],'Semantic':[.7,.8,.62,.7333],'Hybrid RRF':[.8,.9,.64,.82]},index=['Hit@1','Hit@5','Publication precision@5','MRR@5']); st.dataframe(df.style.format('{:.2%}'),use_container_width=True); st.bar_chart(df, stack=False)
    st.markdown('#### End-to-end inference latency · 5 questions per mode')
    lat=pd.DataFrame({'Mean seconds':[1.926209,2.026688,5.283660],'Median seconds':[1.430158,1.426774,2.719815]},index=['Scoped text','Scoped multimodal','Scoped agentic']); st.bar_chart(lat, stack=False); st.dataframe(lat.round(2),use_container_width=True)
    st.markdown('#### Failure analysis')
    for q, note in NOTES.items(): st.markdown(f'**{q}** — {note}')
    st.warning('Q06 recovered all expected numerical pairs but produced four additional false numerical statements (6/10 correct). Same-model verification does not guarantee correctness. Aggregate precision, recall and citation correctness are not yet established.')
    p = ROOT / 'outputs/evaluation/qa_benchmark_results.json'
    if p.exists(): st.download_button('Export local benchmark results',p.read_bytes(),file_name=p.name,mime='application/json')
else:
    st.subheader('About SciLens AI')
    st.markdown('''Multimodal Scientific Literature Analysis

**Pipeline:** publisher acquisition → JATS text, figures and tables → BGE/FAISS + BM25 → source-constrained retrieval → global-local Qwen2.5-VL reasoning → evidence attribution and LangGraph verification.

**Scope:** publisher-assisted scientific question answering. Arbitrary PDF upload and independent PDF extraction are not yet supported in this application. Live mode includes a basic interrogative-claim guard and clearer text-only figure abstention; those changes have not been benchmarked. Scientific claims still require independent review.

**Data:** the five-paper computational pathology corpus is retrieved locally from public PMC resources. The repository does not redistribute the underlying papers, publisher figures or model weights. Review individual article licenses before redistribution.''')
