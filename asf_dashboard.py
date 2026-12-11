import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from PIL import Image

st.set_page_config(page_title='Global ASF Digital Twin',layout='wide')
st.title('Global ASF Surveillance Digital Twin')
st.warning('Research prototype • Synthetic surveillance data • Not for diagnostic or regulatory decisions')
# Approximate municipal centers, not actual farm locations.
places=[('Philippines','Nueva Ecija','Science City of Muñoz',15.72,120.90),('Philippines','Laguna','Los Baños',14.17,121.24),('Philippines','Cebu','Cebu City',10.32,123.90),('Philippines','Davao del Sur','Digos',6.75,125.35),('United States','Iowa','Des Moines',41.59,-93.62),('United States','North Carolina','Raleigh',35.78,-78.64),('Vietnam','Hanoi','Hanoi',21.03,105.85),('Vietnam','Dong Nai','Bien Hoa',10.95,106.82),('Germany','Brandenburg','Potsdam',52.39,13.06),('Germany','Saxony','Dresden',51.05,13.74),('China','Guangdong','Guangzhou',23.13,113.26),('China','Sichuan','Chengdu',30.67,104.07)]
if 'farms' not in st.session_state:
    rng=np.random.default_rng(42); rows=[]
    for c,p,m,lat,lon in places:
        for j in range(10):
            risk=float(rng.uniform(.03,.8)); rows.append(dict(farm=f'FARM-{len(rows)+1:03}',country=c,province=p,municipality=m,barangay=f'Demo local area {j//5+1}',lat=lat+rng.uniform(-.025,.025),lon=lon+rng.uniform(-.025,.025),herd=int(rng.integers(30,500)),prior=risk,risk=risk,result='Not tested'))
    st.session_state.farms=pd.DataFrame(rows); st.session_state.records=[]
f=st.session_state.farms

def warning(p,r):
    return 'Critical' if r=='Positive' or p>=.85 else 'High' if p>=.6 else 'Watch' if p>=.25 or r=='Inconclusive' else 'Low'
def posterior(p,se,sp,r):
    if r not in ('Positive','Negative'): return p
    a,b=(se,1-sp) if r=='Positive' else (1-se,sp)
    return a*p/(a*p+b*(1-p))
f['warning']=[warning(p,r) for p,r in zip(f.risk,f.result)]
st.sidebar.header('Geographic filters'); view=f; depth=0
for col,label in [('country','Country'),('province','Province / State'),('municipality','Municipality / City'),('barangay','Barangay / Local area')]:
    v=st.sidebar.selectbox(label,['All']+sorted(view[col].unique()),key=col)
    if v!='All': view=view[view[col]==v]; depth+=1
farm=st.sidebar.selectbox('Selected farm',view.farm.tolist()); idx=f.index[f.farm==farm][0]
colors={'Low':'#27805c','Watch':'#c49a20','High':'#e07824','Critical':'#bd4545'}
recommend={'Low':'Maintain routine surveillance and biosecurity.','Watch':'Increase monitoring and repeat inconclusive screening.','High':'Arrange prompt veterinary assessment and prioritize confirmatory sampling.','Critical':'Promptly notify authorized veterinary personnel and seek confirmatory testing and official movement guidance.'}
tabs=st.tabs(['Overview & map','Spectral reader','Bio-Analytics','Risk integration','Disease simulation','Records'])
with tabs[0]:
    a,b,c,d=st.columns(4); a.metric('Farms',len(view)); b.metric('High / critical',int(view.warning.isin(['High','Critical']).sum())); c.metric('Animals',int(view.herd.sum())); d.metric('Screened',int((view.result!='Not tested').sum()))
    fig=px.scatter_geo(view,lat='lat',lon='lon',color='warning',color_discrete_map=colors,hover_name='farm',hover_data=['country','province','municipality','barangay','risk'],projection='natural earth')
    if depth: fig.update_geos(fitbounds='locations',projection_type='mercator')
    fig.update_geos(showland=True,landcolor='#e6eee3',showcountries=True,showocean=True,oceancolor='#e1eff5'); fig.update_layout(height=550,margin=dict(l=0,r=0,t=0,b=0)); st.plotly_chart(fig,use_container_width=True)
    worst=max(view.warning,key=['Low','Watch','High','Critical'].index); st.subheader('Area warning: '+worst); st.write(recommend[worst]); st.dataframe(view.drop(columns=['lat','lon']),hide_index=True)
    st.caption('Area warning is the maximum farm warning, not an official geographic classification. Zoom fits synthetic locations, not administrative polygons.')
with tabs[1]:
    st.header('Batch spectral analysis'); wave=np.arange(400,701,5); rng=np.random.default_rng(12); demo=pd.DataFrame({'wavelength_nm':wave})
    for group,amp in [('negative',.04),('positive',.74),('sample',.42)]:
        for j in range(1,4): demo[f'{group}_{j}']=.08+amp*np.exp(-((wave-540)/54)**2)+rng.normal(0,.006,len(wave))
    st.download_button('Download synthetic CSV template',demo.to_csv(index=False),'spectral_template.csv'); upload=st.file_uploader('Import measured spectral CSV',type='csv',key='spectral'); df=demo
    try:
        if upload: df=pd.read_csv(upload)
        groups={g:[c for c in df if c.startswith(g+'_')] for g in ['negative','positive','sample']}
        if not all(groups.values()): raise ValueError('Include negative_*, positive_* and sample_* columns.')
        df=df[['wavelength_nm']+sum(groups.values(),[])].apply(pd.to_numeric,errors='raise').sort_values('wavelength_nm')
        if df.empty or not np.isfinite(df.to_numpy()).all() or df.wavelength_nm.duplicated().any(): raise ValueError('Use finite readings and unique wavelengths.')
        show=st.checkbox('Show replicate curves',True); means=pd.DataFrame({'wavelength_nm':df.wavelength_nm})
        for g,cols in groups.items(): means[g]=df[cols].mean(axis=1)
        plot=px.line(means,x='wavelength_nm',y=list(groups),labels={'value':'Absorbance (AU)','wavelength_nm':'Wavelength (nm)'})
        if show:
            for g,cols in groups.items():
                for col in cols: plot.add_scatter(x=df.wavelength_nm,y=df[col],mode='lines',name=col,opacity=.25)
        st.plotly_chart(plot,use_container_width=True); wl=st.selectbox('Analysis wavelength (nm)',df.wavelength_nm.tolist(),index=len(df)//2); row=df.loc[df.wavelength_nm==wl].iloc[0]; stats=[]
        for g,cols in groups.items():
            vals=row[cols].astype(float); mean=vals.mean(); sd=vals.std(ddof=1); stats.append({'Group':g,'n':len(vals),'Mean':mean,'SD':sd,'CV (%)':100*sd/abs(mean) if mean else np.nan})
        st.dataframe(pd.DataFrame(stats)); n,p,s=[x['Mean'] for x in stats]; st.metric('Normalized sample response',f'{100*(s-n)/(p-n):.2f}%' if abs(p-n)>1e-12 else 'Undefined'); st.caption('Descriptive response only; no validated diagnostic threshold. Uploaded data stay in this session.'); st.download_button('Export statistics',pd.DataFrame(stats).to_csv(index=False),'spectral_stats.csv')
    except Exception as e: st.error(str(e))
with tabs[2]:
    st.header('Bio-Analytics companion'); st.caption('Independent RGB analysis, not the original AARTHi app or its proprietary algorithms.')
    img=st.file_uploader('Upload assay image',type=['png','jpg','jpeg']); csv=st.file_uploader('Import Bio-Analytics CSV',type='csv',key='bio')
    if img:
        im=Image.open(img).convert('RGB'); st.image(im,width=300); w,h=im.size; x=st.slider('Horizontal ROI (%)',0,100,(25,75)); y=st.slider('Vertical ROI (%)',0,100,(25,75)); roi=np.asarray(im)[int(h*y[0]/100):int(h*y[1]/100),int(w*x[0]/100):int(w*x[1]/100)]
        if roi.size:
            r,g,b=roi.mean(axis=(0,1)); st.write({'R':r,'G':g,'B':b,'R/B':r/b if b else None,'Mean intensity':(r+g+b)/3})
    if csv:
        try: st.dataframe(pd.read_csv(csv))
        except Exception as e: st.error(str(e))
with tabs[3]:
    st.header('Bayesian evidence integration'); p=float(f.loc[idx,'prior']); st.write(f'{farm} • Field prior: {p:.1%}'); se=st.slider('Hypothetical sensitivity',.5,.99,.90); sp=st.slider('Hypothetical specificity',.5,.99,.95); result=st.selectbox('Simulated screening result',['Positive','Negative','Inconclusive']); post=posterior(p,se,sp,result); level=warning(post,result); st.metric('Updated probability',f'{post:.1%}'); st.subheader(level); st.write(recommend[level]); source=st.selectbox('Evidence source',['Spectral reader (simulated)','Bio-Analytics (simulated)']);
    if st.button('Apply simulated evidence'):
        f.loc[idx,['risk','result']]=[post,result]; st.session_state.records.append(dict(farm=farm,source=source,prior=p,posterior=post,result=result,warning=level,timestamp=pd.Timestamp.now(tz='UTC').isoformat())); st.rerun()
    st.caption('Uses one screening result per farm; does not accumulate correlated evidence or infer diagnosis from uploaded measurements.')
with tabs[4]:
    st.header('Illustrative surveillance scenarios'); days=st.slider('Horizon (days)',7,60,30); budget=st.slider('Sampling capacity per period',1,50,20); t=np.arange(days+1); N=len(view); initial=min(4,N); rates={'Conventional':.092,'ML-targeted':.078,'Biosensor-only':.083,'Static integration':.065,'Integrated twin':max(.025,.086-.0016*budget)}; sim=pd.DataFrame({'Day':t,**{k:np.minimum(N,initial*np.exp(r*t)) for k,r in rates.items()}}); st.plotly_chart(px.line(sim,x='Day',y=list(rates),labels={'value':'Illustrative affected farms'}),use_container_width=True); st.dataframe(sim.tail(1)); st.caption('Assumed exponential curves, not a calibrated transmission model or demonstrated intervention effect.')
with tabs[5]:
    st.header('Session records'); records=pd.DataFrame(st.session_state.records); st.dataframe(records); st.download_button('Export evidence records',records.to_csv(index=False),'asf_records.csv'); st.download_button('Export selected farm data',view.to_csv(index=False),'asf_farms.csv')
