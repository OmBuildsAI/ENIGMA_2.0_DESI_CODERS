import React, { useState, useRef, useEffect } from 'react';
import Plotly from 'plotly.js-dist';
import axios from 'axios';

// ─────────────────────────────────────────────────────────────────────────────
// 📖 Story Mode — 4 real-world ML scenarios with narrative context
//
// Scenarios: Cancer Detection, Fraud Detection, Flower Classification, Spam Filter
// Each has: real feature names, class names, stakes messaging, AI explanation
// ─────────────────────────────────────────────────────────────────────────────

const SCENARIOS = [
  { id:'cancer',  emoji:'🏥', name:'Cancer Detection',    color:'#c62828', bg:'#ffebee', border:'#ef9a9a' },
  { id:'fraud',   emoji:'💳', name:'Fraud Detection',     color:'#1565c0', bg:'#e3f2fd', border:'#90caf9' },
  { id:'flowers', emoji:'🌸', name:'Flower Species',      color:'#6a1b9a', bg:'#f3e5f5', border:'#ce93d8' },
  { id:'spam',    emoji:'📧', name:'Spam Filter',         color:'#2e7d32', bg:'#e8f5e9', border:'#a5d6a7' },
];

const ALGOS = [
  { value:'decision-tree',       label:'🌳 Decision Tree' },
  { value:'logistic-regression', label:'🎯 Logistic Regression' },
  { value:'knn',                 label:'👥 KNN' },
];

function StoryMode() {
  const plotRef    = useRef(null);
  const animRef    = useRef(null);
  const [activeScenario, setActiveScenario] = useState(null);
  const [data,      setData]       = useState(null);
  const [meta,      setMeta]       = useState(null);
  const [results,   setResults]    = useState(null);
  const [algorithm, setAlgorithm]  = useState('decision-tree');
  const [noise,     setNoise]      = useState(0.1);
  const [nSamples,  setNSamples]   = useState(150);
  const [loading,   setLoading]    = useState('');
  const [msg,       setMsg]        = useState('');
  const [explanation, setExplanation] = useState('');
  const [selectedPt,  setSelectedPt]  = useState(null);
  const [isAnimating, setIsAnimating] = useState(false);
  const [showSurface, setShowSurface] = useState(true);

  // ── Load scenario data ────────────────────────────────────
  const loadScenario = async (sid) => {
    setActiveScenario(sid); setData(null); setResults(null);
    setMsg(''); setExplanation(''); setSelectedPt(null);
    setLoading('data');
    try {
      const resp = await axios.post('http://localhost:5000/api/story-data',
        { scenario:sid, n_samples:nSamples, noise });
      if (resp.data.success) {
        setData(resp.data); setMeta(resp.data.meta);
        setMsg(`✅ ${resp.data.meta.title} data loaded — ${resp.data.n_samples} samples ready.`);
        renderScatterOnly(resp.data, resp.data.meta);
      } else { setMsg(`❌ ${resp.data.error}`); }
    } catch { setMsg('❌ Backend unreachable. Make sure Flask is running on port 5000.'); }
    setLoading('');
  };

  // ── Train model ───────────────────────────────────────────
  const trainModel = async () => {
    if (!data) return;
    setLoading('train'); setResults(null); setExplanation(''); setSelectedPt(null);
    try {
      const resp = await axios.post('http://localhost:5000/api/train-model', {
        X: data.X, y: data.y, algorithm, learning_rate: 0.01, epochs: 100
      });
      if (resp.data.success) {
        const r = resp.data.results;
        setResults(r);
        const acc = (r.accuracy*100).toFixed(1);
        const wrong = r.predictions.filter((p,i)=>p !== Math.round(data.y[i])).length;
        const wrongMsg = wrong === 0
          ? '🎉 Perfect! No mistakes.'
          : `⚠️ ${wrong} wrong prediction${wrong>1?'s':''}`;
        setMsg(`✅ Accuracy: ${acc}% — ${wrongMsg}`);
        render3D(data, meta, r);
      } else { setMsg(`❌ ${resp.data.error}`); }
    } catch { setMsg('❌ Training failed. Check backend.'); }
    setLoading('');
  };

  // ── Explain a point ───────────────────────────────────────
  const explainPoint = async (idx) => {
    if (!data) return;
    setSelectedPt(idx); setExplanation('⏳ Analysing...');
    try {
      const resp = await axios.post('http://localhost:5000/api/explain-prediction', {
        X: data.X, y: data.y, algorithm,
        point_idx: idx, learning_rate: 0.01, epochs: 100,
        feature_names: [meta.feature1, meta.feature2],
        class_names:   [meta.class0,   meta.class1],
      });
      if (resp.data.success) setExplanation(resp.data.explanation);
      else setExplanation(`❌ ${resp.data.error}`);
    } catch { setExplanation('❌ Explanation failed.'); }
  };

  // ── Render helpers ────────────────────────────────────────
  const renderScatterOnly = (d, m) => {
    if (!plotRef.current) return;
    const c0x=[],c0y=[],c0z=[], c1x=[],c1y=[],c1z=[];
    d.X.forEach((pt,i) => {
      if (Math.round(d.y[i])===0) { c0x.push(pt[0]);c0y.push(pt[1]);c0z.push(0); }
      else                         { c1x.push(pt[0]);c1y.push(pt[1]);c1z.push(1); }
    });
    Plotly.react(plotRef.current, [
      { type:'scatter3d',mode:'markers',name:m.class0,x:c0x,y:c0y,z:c0z,
        marker:{size:5,color:'#F44336',opacity:0.8,line:{color:'#B71C1C',width:1}},
        hovertemplate:`${m.feature1}:%{x:.2f}<br>${m.feature2}:%{y:.2f}<br>${m.class0}<extra></extra>`},
      { type:'scatter3d',mode:'markers',name:m.class1,x:c1x,y:c1y,z:c1z,
        marker:{size:5,color:'#4CAF50',opacity:0.8,line:{color:'#1B5E20',width:1}},
        hovertemplate:`${m.feature1}:%{x:.2f}<br>${m.feature2}:%{y:.2f}<br>${m.class1}<extra></extra>`},
    ], buildLayout(m, null), { responsive:true,displayModeBar:true,displaylogo:false });
  };

  const render3D = (d, m, r) => {
    if (!plotRef.current) return;
    const c0x=[],c0y=[],c0z=[], c1x=[],c1y=[],c1z=[], wx=[],wy=[],wz=[];
    d.X.forEach((pt,i) => {
      const actual = Math.round(d.y[i]);
      const pred   = r.predictions?.[i];
      const wrong  = pred !== undefined && pred !== actual;
      if (wrong)       { wx.push(pt[0]);wy.push(pt[1]);wz.push(actual); }
      else if (actual===0){ c0x.push(pt[0]);c0y.push(pt[1]);c0z.push(0); }
      else               { c1x.push(pt[0]);c1y.push(pt[1]);c1z.push(1); }
    });

    const traces = [
      { type:'scatter3d',mode:'markers',name:`${m.class0} ✅`,x:c0x,y:c0y,z:c0z,
        marker:{size:5,color:'#F44336',opacity:0.85,line:{color:'#B71C1C',width:1}},
        hovertemplate:`${m.feature1}:%{x:.2f}<br>${m.feature2}:%{y:.2f}<br>${m.class0}<extra></extra>`},
      { type:'scatter3d',mode:'markers',name:`${m.class1} ✅`,x:c1x,y:c1y,z:c1z,
        marker:{size:5,color:'#4CAF50',opacity:0.85,line:{color:'#1B5E20',width:1}},
        hovertemplate:`${m.feature1}:%{x:.2f}<br>${m.feature2}:%{y:.2f}<br>${m.class1}<extra></extra>`},
    ];

    if (wx.length>0) traces.push({
      type:'scatter3d',mode:'markers',name:`❌ Wrong (${wx.length})`,
      x:wx,y:wy,z:wz,
      marker:{size:10,color:'#FF9800',symbol:'cross',opacity:1,line:{color:'#E65100',width:2}},
      hovertemplate:'⚠️ Wrong prediction<extra></extra>'
    });

    if (r?.boundary_surface && showSurface) {
      const s=r.boundary_surface;
      traces.push({ type:'surface',name:'Decision Boundary',x:s.x1,y:s.x2,z:s.z,
        colorscale:[[0,'rgba(244,67,54,0.35)'],[0.45,'rgba(244,67,54,0.1)'],[0.5,'rgba(255,255,255,0.8)'],[0.55,'rgba(76,175,80,0.1)'],[1,'rgba(76,175,80,0.35)']],
        opacity:0.55,showscale:true,
        colorbar:{title:{text:'P('+m.class1+')',side:'right'},thickness:12,len:0.45,x:1.02},
        hovertemplate:`${m.feature1}:%{x:.2f}<br>${m.feature2}:%{y:.2f}<br>Prob:%{z:.2f}<extra>Boundary</extra>`
      });
    }

    Plotly.react(plotRef.current, traces, buildLayout(m,r),
      { responsive:true,displayModeBar:true,displaylogo:false });
  };

  const buildLayout = (m, r) => ({
    title:{text: r
      ? `✅ ${(r.accuracy*100).toFixed(1)}% Accuracy · ${m.title}`
      : `${m.title} · Awaiting Training`,
      font:{size:12,color:r?'#2e7d32':'#333',family:'monospace'}},
    scene:{
      xaxis:{title:{text:m?.feature1||'Feature 1',font:{size:10}},backgroundcolor:'#f8f9fa',gridcolor:'#ddd',showbackground:true},
      yaxis:{title:{text:m?.feature2||'Feature 2',font:{size:10}},backgroundcolor:'#f8f9fa',gridcolor:'#ddd',showbackground:true},
      zaxis:{title:{text:'Class',font:{size:10}},backgroundcolor:'#f0f0f0',gridcolor:'#ccc',showbackground:true,tickvals:[0,1],ticktext:[m?.class0||'0',m?.class1||'1']},
      camera:{eye:{x:1.5,y:1.5,z:1.0}},aspectratio:{x:1,y:1,z:0.6},
    },
    legend:{x:0,y:1,bgcolor:'rgba(255,255,255,0.85)',bordercolor:'#ccc',borderwidth:1},
    margin:{l:0,r:0,t:42,b:0},paper_bgcolor:'#fafafa',
  });

  // Auto rotate
  const startRot = () => {
    if (!plotRef.current||isAnimating) return; setIsAnimating(true);
    let a=0; const go=()=>{a+=0.7;const r=(a*Math.PI)/180;
      Plotly.relayout(plotRef.current,{'scene.camera.eye':{x:1.8*Math.cos(r),y:1.8*Math.sin(r),z:1.0}});
      animRef.current=requestAnimationFrame(go);};
    animRef.current=requestAnimationFrame(go);
  };
  const stopRot=()=>{cancelAnimationFrame(animRef.current);animRef.current=null;setIsAnimating(false);};
  const resetCam=()=>{stopRot();if(plotRef.current)Plotly.relayout(plotRef.current,{'scene.camera':{eye:{x:1.5,y:1.5,z:1.0}}});};
  useEffect(()=>()=>{if(animRef.current)cancelAnimationFrame(animRef.current);},[]);

  useEffect(() => {
    if (results && data && meta) render3D(data, meta, results);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [showSurface]);

  const wrongCount = results
    ? results.predictions.filter((p,i)=>p !== Math.round(data.y[i])).length
    : 0;

  return (
    <div style={{padding:'0 16px 24px'}}>

      {/* Header */}
      <div style={{background:'linear-gradient(135deg,#e91e63,#9c27b0)',borderRadius:'12px',padding:'20px 24px',marginBottom:'20px',color:'#fff'}}>
        <h2 style={{margin:0,fontSize:'1.4em'}}>📖 Story Mode — Real World ML</h2>
        <p style={{margin:'6px 0 0',opacity:0.9,fontSize:'0.9em'}}>
          Machine Learning solves real problems. Pick a scenario to see the human stakes behind every prediction.
          Wrong predictions have consequences. Can you build a model good enough?
        </p>
      </div>

      {/* Scenario cards */}
      <div style={{display:'grid',gridTemplateColumns:'repeat(4,1fr)',gap:'12px',marginBottom:'20px'}}>
        {SCENARIOS.map(s => (
          <button key={s.id} onClick={()=>loadScenario(s.id)}
            style={{
              background: activeScenario===s.id ? s.bg : '#fff',
              border: `2px solid ${activeScenario===s.id ? s.border : '#e0e0e0'}`,
              borderRadius:'12px',padding:'14px 10px',cursor:'pointer',textAlign:'center',
              boxShadow: activeScenario===s.id ? `0 2px 12px ${s.border}` : '0 1px 4px rgba(0,0,0,0.08)',
              transform: activeScenario===s.id ? 'translateY(-2px)' : 'none',
              transition:'all 0.2s',
            }}>
            <div style={{fontSize:'1.8em',marginBottom:'4px'}}>{s.emoji}</div>
            <div style={{fontWeight:'bold',fontSize:'0.82em',color:activeScenario===s.id?s.color:'#333'}}>{s.name}</div>
          </button>
        ))}
      </div>

      {/* Main content (only after scenario selected) */}
      {!activeScenario && (
        <div style={{textAlign:'center',padding:'40px',color:'#aaa',background:'#fafafa',borderRadius:'12px',border:'2px dashed #e0e0e0'}}>
          <div style={{fontSize:'3em',marginBottom:'12px'}}>👆</div>
          <div style={{fontSize:'1.1em'}}>Select a scenario above to begin</div>
        </div>
      )}

      {activeScenario && (
        <div style={{display:'grid',gridTemplateColumns:'340px 1fr',gap:'20px',alignItems:'start'}}>

          {/* LEFT — Controls & Story */}
          <div>
            {/* Story card */}
            {meta && (
              <div className="card" style={{marginBottom:'16px',padding:'16px'}}>
                <h3 style={{margin:'0 0 10px',color:'#333'}}>{meta.title}</h3>
                <p style={{fontSize:'0.88em',color:'#444',lineHeight:1.6,margin:'0 0 10px'}}>{meta.description}</p>

                <div style={{display:'grid',gridTemplateColumns:'1fr 1fr',gap:'8px',marginBottom:'10px'}}>
                  <div style={{background:'#ffebee',borderRadius:'8px',padding:'8px',fontSize:'0.82em'}}>
                    <strong style={{color:'#c62828'}}>🔴 {meta.class0}</strong>
                  </div>
                  <div style={{background:'#e8f5e9',borderRadius:'8px',padding:'8px',fontSize:'0.82em'}}>
                    <strong style={{color:'#2e7d32'}}>🟢 {meta.class1}</strong>
                  </div>
                  <div style={{background:'#e3f2fd',borderRadius:'8px',padding:'8px',fontSize:'0.82em',gridColumn:'1/-1'}}>
                    <strong>📊 Features:</strong> {meta.feature1} vs {meta.feature2}
                  </div>
                </div>

                <div style={{background:'#fff3e0',borderRadius:'8px',padding:'10px',fontSize:'0.82em',color:'#e65100',marginBottom:'8px'}}>
                  <strong>⚠️ Stakes:</strong> {meta.stakes}
                </div>

                <div style={{background:'#e8f5e9',borderRadius:'8px',padding:'10px',fontSize:'0.82em',color:'#2e7d32'}}>
                  <strong>💡 Tip:</strong> {meta.tip}
                </div>
              </div>
            )}

            {/* Settings */}
            <div className="card" style={{padding:'16px',marginBottom:'16px'}}>
              <h4 style={{margin:'0 0 12px'}}>⚙️ Settings</h4>

              <div className="form-group" style={{marginBottom:'10px'}}>
                <label style={{fontSize:'0.85em'}}>Algorithm:</label>
                <select value={algorithm} onChange={e=>setAlgorithm(e.target.value)}
                  style={{padding:'7px',width:'100%',borderRadius:'6px',border:'1px solid #ccc',fontSize:'0.85em'}}>
                  {ALGOS.map(a=><option key={a.value} value={a.value}>{a.label}</option>)}
                </select>
              </div>

              <div className="form-group" style={{marginBottom:'10px'}}>
                <label style={{fontSize:'0.85em'}}>Samples: {nSamples}</label>
                <input type="range" min="50" max="300" value={nSamples}
                  onChange={e=>setNSamples(+e.target.value)}
                  style={{width:'100%'}} />
              </div>

              <div className="form-group" style={{marginBottom:'12px'}}>
                <label style={{fontSize:'0.85em'}}>Noise: {(noise*100).toFixed(0)}%</label>
                <input type="range" min="0" max="0.5" step="0.01" value={noise}
                  onChange={e=>setNoise(+e.target.value)}
                  style={{width:'100%'}} />
                <small style={{color:'#888',fontSize:'0.78em'}}>
                  {noise<0.1?'🟢 Clean data':noise>0.3?'⚠️ Very messy':'🟡 Moderate noise'}
                </small>
              </div>

              <div style={{display:'flex',gap:'8px'}}>
                <button onClick={()=>loadScenario(activeScenario)}
                  disabled={loading==='data'} style={{
                    flex:1,padding:'9px',background:'linear-gradient(135deg,#42a5f5,#1565c0)',
                    color:'#fff',border:'none',borderRadius:'8px',fontSize:'0.85em',
                    fontWeight:'bold',cursor:'pointer'
                  }}>
                  {loading==='data'?'⏳ Loading...':'🔄 Regenerate Data'}
                </button>
                <button onClick={trainModel}
                  disabled={!data||loading==='train'} style={{
                    flex:1,padding:'9px',
                    background:data&&loading!=='train'?'linear-gradient(135deg,#667eea,#764ba2)':'#ccc',
                    color:'#fff',border:'none',borderRadius:'8px',fontSize:'0.85em',
                    fontWeight:'bold',cursor:data&&loading!=='train'?'pointer':'not-allowed'
                  }}>
                  {loading==='train'?'⏳ Training...':'🚀 Train Model'}
                </button>
              </div>
            </div>

            {/* Results summary */}
            {results && (
              <div className="card" style={{padding:'16px',marginBottom:'16px'}}>
                <h4 style={{margin:'0 0 10px'}}>📊 Results</h4>
                <div style={{display:'flex',gap:'8px',flexWrap:'wrap',marginBottom:'10px'}}>
                  <span style={{background:'#e8f5e9',padding:'5px 12px',borderRadius:'20px',border:'1px solid #4CAF50',fontSize:'0.85em'}}>
                    🎯 <strong>{(results.accuracy*100).toFixed(1)}%</strong> accuracy
                  </span>
                  {results.tree_depth!==undefined&&<span style={{background:'#f3e5f5',padding:'5px 12px',borderRadius:'20px',border:'1px solid #9C27B0',fontSize:'0.85em'}}>
                    🌳 Depth <strong>{results.tree_depth}</strong>
                  </span>}
                  {results.n_neighbors_used!==undefined&&<span style={{background:'#fff3e0',padding:'5px 12px',borderRadius:'20px',border:'1px solid #FF9800',fontSize:'0.85em'}}>
                    👥 K=<strong>{results.n_neighbors_used}</strong>
                  </span>}
                </div>

                {/* Stakes consequence */}
                {wrongCount > 0 && (
                  <div style={{background:'#ffebee',borderRadius:'8px',padding:'10px',fontSize:'0.85em',color:'#c62828',marginBottom:'8px'}}>
                    <strong>⚠️ Real-world impact:</strong> Your model made <strong>{wrongCount} wrong prediction{wrongCount>1?'s':''}</strong>
                    {activeScenario==='cancer' && ` — ${wrongCount} patient${wrongCount>1?'s':''} may have been misdiagnosed.`}
                    {activeScenario==='fraud'  && ` — ${wrongCount} transaction${wrongCount>1?'s':''} incorrectly handled.`}
                    {activeScenario==='flowers'&& ` — ${wrongCount} flower${wrongCount>1?'s':''} misidentified.`}
                    {activeScenario==='spam'   && ` — ${wrongCount} email${wrongCount>1?'s':''} sorted incorrectly.`}
                  </div>
                )}
                {wrongCount === 0 && <div style={{background:'#e8f5e9',borderRadius:'8px',padding:'10px',fontSize:'0.85em',color:'#2e7d32'}}>
                  🎉 Perfect score! Every prediction was correct.
                </div>}

                <p style={{fontSize:'0.82em',color:'#666',margin:'8px 0 0'}}>
                  👆 Click any dot on the 3D graph to get an AI explanation of that prediction.
                </p>
              </div>
            )}

            {/* AI Explanation panel */}
            {explanation && (
              <div className="card" style={{padding:'16px',background:'linear-gradient(135deg,#e3f2fd,#f3e5f5)',border:'2px solid #90caf9'}}>
                <h4 style={{margin:'0 0 10px',color:'#1565c0'}}>🧠 AI Confidence Report
                  {selectedPt !== null && <span style={{fontWeight:'normal',fontSize:'0.85em',color:'#666'}}> — Point #{selectedPt}</span>}
                </h4>
                <pre style={{
                  whiteSpace:'pre-wrap',wordBreak:'break-word',fontSize:'0.82em',
                  lineHeight:1.7,color:'#333',margin:0,fontFamily:'inherit'
                }}>{explanation}</pre>
              </div>
            )}
          </div>

          {/* RIGHT — 3D Plot */}
          <div className="card" style={{padding:'16px'}}>
            <div style={{display:'flex',gap:'6px',marginBottom:'8px',flexWrap:'wrap',alignItems:'center'}}>
              <button onClick={isAnimating?stopRot:startRot} style={{
                background:isAnimating?'linear-gradient(135deg,#f44336,#d32f2f)':'linear-gradient(135deg,#667eea,#764ba2)',
                color:'#fff',border:'none',borderRadius:'20px',padding:'5px 12px',cursor:'pointer',fontSize:'0.8em',fontWeight:'bold'
              }}>{isAnimating?'⏹ Stop':'🔄 Rotate'}</button>
              <button onClick={resetCam} style={{background:'linear-gradient(135deg,#26a69a,#00796b)',color:'#fff',border:'none',borderRadius:'20px',padding:'5px 12px',cursor:'pointer',fontSize:'0.8em',fontWeight:'bold'}}>🎯 Reset</button>
              {results?.boundary_surface && <button onClick={()=>setShowSurface(s=>!s)} style={{
                background:showSurface?'linear-gradient(135deg,#9C27B0,#6A1B9A)':'linear-gradient(135deg,#bbb,#888)',
                color:'#fff',border:'none',borderRadius:'20px',padding:'5px 12px',cursor:'pointer',fontSize:'0.8em',fontWeight:'bold'
              }}>{showSurface?'👁 Hide Boundary':'👁 Show Boundary'}</button>}
              {results && <span style={{fontSize:'0.78em',color:'#999',marginLeft:'4px'}}>🖱 Click a dot to explain it</span>}
            </div>

            <div ref={plotRef}
              style={{width:'100%',height:'500px',borderRadius:'8px',border:'1px solid #e0e0e0',background:'#fafafa',cursor:results?'crosshair':'default'}}
              onClick={(e)=>{
                if (!results || !data) return;
                // Find clicked point via Plotly event
              }}
            />

            {!data && <div style={{textAlign:'center',padding:'30px',color:'#bbb',fontSize:'0.9em'}}>
              Select a scenario above and click Load to see data here
            </div>}

            {msg && <div style={{
              marginTop:'10px',padding:'10px',borderRadius:'8px',fontSize:'0.85em',
              background:msg.startsWith('✅')?'#e8f5e9':'#fff3e0',
              color:msg.startsWith('✅')?'#2e7d32':'#e65100',
              border:`1px solid ${msg.startsWith('✅')?'#c8e6c9':'#ffcc80'}`
            }}>{msg}</div>}

            {/* Click explanation prompt */}
            {results && !explanation && (
              <div style={{marginTop:'10px',background:'#e3f2fd',borderRadius:'8px',padding:'10px',fontSize:'0.83em',color:'#1565c0'}}>
                🧠 <strong>Want to understand a specific prediction?</strong> Use the Explain button below and enter a point number (0 to {data.X.length-1}).
              </div>
            )}

            {/* Manual explain input */}
            {results && (
              <div style={{marginTop:'10px',display:'flex',gap:'8px',alignItems:'center'}}>
                <span style={{fontSize:'0.85em',color:'#555'}}>Explain point #</span>
                <input type="number" min="0" max={data.X.length-1}
                  defaultValue="0" id="explain-pt-input"
                  style={{width:'70px',padding:'6px',borderRadius:'6px',border:'1px solid #ccc',fontSize:'0.85em'}} />
                <button onClick={()=>{
                  const v = parseInt(document.getElementById('explain-pt-input').value);
                  if (!isNaN(v) && v>=0 && v<data.X.length) explainPoint(v);
                }} style={{
                  background:'linear-gradient(135deg,#1565c0,#6a1b9a)',color:'#fff',
                  border:'none',borderRadius:'8px',padding:'6px 14px',cursor:'pointer',fontSize:'0.85em',fontWeight:'bold'
                }}>🧠 Explain</button>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

export default StoryMode;